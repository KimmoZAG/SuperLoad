import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_cost_connector import connector_class
from superload.integrations.dynamic import DynamicConfig, DynamicIndex
from superload.integrations.hybrid import PendingHybridPrefixes, Snapshot


def prompt(number, length=2048):
    return [number] * (length + 1)


@unittest.skipUnless(os.name == "posix", "Linux file and directory semantics")
class TestRecycling(unittest.TestCase):
    def open(self, **opts):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.options = dict(path=tmp.name, dynamic_store_mib=102, eviction="lru") | opts
        self.cfg = DynamicConfig(self.options, "test")
        self.prefixes = PendingHybridPrefixes(2048, 20)
        store = DynamicIndex(self.cfg, self.prefixes)
        self.addCleanup(store.close)
        return store

    def add(self, store, number):
        entry = store.reserve(prompt(number), 2048)
        self.assertIsNotNone(entry)
        store.publish((0, 1), (entry,))
        return entry

    def test_pin_at_allocation_not_lookup_and_release_after_tp(self):
        store = self.open(dynamic_store_mib=51)
        old = self.add(store, 1)
        host = object.__new__(connector_class())
        host.index, host.dynamic, host.budget = store, self.cfg, None
        host.prefix_reuse, host.pending_prefixes, host.pending = False, None, []
        host.mode, host.prefill_policy = "dynamic", "shared"
        host.states, host.block_size = (False, True), 2048
        host._kv_cache_config = SimpleNamespace(num_blocks=10)
        blocks = SimpleNamespace(get_block_ids=lambda: ([1], [2]))
        for i in (1, 2):
            req = SimpleNamespace(request_id=str(i), prompt_token_ids=prompt(1), cache_salt=None,
                                  mm_features=[], prompt_embeds=None, lora_request=None, num_preemptions=0)
            self.assertEqual(host.get_num_new_matched_tokens(req, 0), (2048, True))
            self.assertNotIn(str(i), store.pool.readers)
            host.update_state_after_alloc(req, blocks, 2048)
            host.request_finished_all_groups(req, ())
        for done in (None, {"2"}, {"2"}):
            host.update_connector_output(SimpleNamespace(finished_recving=done, kv_connector_worker_meta=None))
            self.assertIsNone(store.reserve(prompt(3), 2048))
        host.update_connector_output(SimpleNamespace(finished_recving={"1"}, kv_connector_worker_meta=None))
        self.assertEqual(self.add(store, 3).first_page, old.first_page)

    def test_select_policy_and_preserve_pending(self):
        for policy in ("lru", "fifo"):
            store = self.open(eviction=policy)
            a, b = self.add(store, 1), self.add(store, 2)
            store.pool.pin("read", a.key)
            store.pool.complete({"read"})
            before = self.cfg.manifest.read_bytes()
            self.assertIsNotNone(store.candidate(prompt(3)))
            self.assertIsNone(store.reserve(prompt(3), 123))
            self.assertEqual(self.cfg.manifest.read_bytes(), before)
            third = store.reserve(prompt(3), 2048)
            self.assertEqual(third.first_page, (b if policy == "lru" else a).first_page)
            fourth = store.reserve(prompt(4), 2048)
            self.assertNotEqual(fourth.first_page, third.first_page)
            self.assertIsNone(store.reserve(prompt(5), 2048))
            store.acknowledge((1,), (third, fourth))
            self.assertIsNone(store.match(prompt(3)))
            store.acknowledge((0,), (third, fourth))
            self.assertEqual(store.pool.reclaimed, 102)
            self.assertEqual(store.pages, 102)
            store.close()
            restored = DynamicIndex(self.cfg)
            self.addCleanup(restored.close)
            self.assertEqual(restored.entries, store.entries)

    def test_no_fragmentation_purge_and_no_eviction_on_oversize(self):
        store = self.open(dynamic_store_mib=153)
        a, b, c = (self.add(store, n) for n in range(3))
        store.pool.pin("b", b.key)
        self.assertIsNone(store.reserve(prompt(4, 4096), 4096))
        store.pool.complete({"b"})
        self.assertIsNone(store.reserve(prompt(4, 14336), 14336))
        self.assertEqual(store.pool.evictions, 0)
        new = store.reserve(prompt(4, 4096), 4096)
        self.assertEqual((new.first_page, new.blocks), (0, 71))
        self.assertEqual(list(store.entries.values()), [c])
        self.assertEqual(store.pages, 122)

    def test_unpublish_before_any_overwrite_and_forget_old_donors(self):
        store = self.open(dynamic_store_mib=51)
        first = self.add(store, 1)
        cache = self.prefixes
        transfer = Snapshot("old", first.key, (), 2048, 0)
        cache.record(transfer)
        cache.resident[5] = (transfer, [])
        cache.compare("other", first.key, lambda: True)
        cache.compare("a", "b", lambda: True)
        with patch.object(Path, "replace", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                store.reserve(prompt(2), 2048)
        self.assertIn(first.key, store.entries)
        second = store.reserve(prompt(2), 2048)
        self.assertFalse(cache.loads or cache.resident)
        self.assertEqual(list(cache.verified), [("a", "b")])
        store.acknowledge((0,), (second,))
        store.close()
        restored = DynamicIndex(self.cfg)
        self.addCleanup(restored.close)
        self.assertFalse(restored.entries)
        self.assertEqual(self.add(restored, 3).first_page, 0)

    def test_sparse_restart_and_integrity(self):
        store = self.open()
        self.add(store, 1)
        self.add(store, 2)
        self.add(store, 3)
        store.close()
        with self.assertRaisesRegex(ValueError, "offline compaction"):
            DynamicIndex(DynamicConfig(self.options | dict(eviction="append"), "test"))
        reader = DynamicIndex(DynamicConfig(self.options | dict(eviction="append", write_back=False), "test"))
        self.assertEqual(reader.match(prompt(3))[1], 2048)
        reader.close()
        data = json.loads(self.cfg.manifest.read_bytes())
        data["entries"][1]["first_page"] = 1
        self.cfg.manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            DynamicIndex(self.cfg)

    def test_invalid_options(self):
        self.open()
        for opts in (dict(host_cache_mib=1), dict(eviction="lfu"), dict(write_back=False)):
            with self.assertRaises(ValueError):
                DynamicConfig(self.options | opts, "test")
