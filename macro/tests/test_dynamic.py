import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from superload.integrations.dynamic import DynamicConfig, DynamicIndex, DynamicShard, Entry, eligible, payload_bytes
from superload.integrations.hybrid import PAGE


class TestDynamicStore(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.options = dict(path=tmp.name, snapshot_stride=128, dynamic_store_mib=100)
        self.config = DynamicConfig(self.options, "model")
        self.tokens = list(range(3600))
        if os.name != "posix":
            lock = patch("superload.integrations.dynamic.exclusive", side_effect=lambda path: path.open("a+b"))
            lock.start()
            self.addCleanup(lock.stop)

    def open_index(self, config=None):
        store = DynamicIndex(config or self.config)
        self.addCleanup(store.close)
        return store

    def test_alignment_and_exact_partial_bytes(self):
        self.assertEqual([self.config.boundary(k) for k in (127, 128, 441, 2047, 2048, 4100)],
                         [0, 128, 384, 1920, 2048, 4096])
        self.assertEqual(payload_bytes(128), 32*PAGE-49152)
        self.assertEqual(payload_bytes(2048), 51*PAGE-304*1024)
        for overrides in (dict(snapshot_stride=0), dict(snapshot_stride=96),
                          dict(dynamic_store_mib=0), dict(write_back="false")):
            with self.assertRaises(ValueError):
                DynamicConfig(self.options | overrides, "model")

    def test_only_both_ranks_publish_and_longest_committed_prefix_wins(self):
        store = self.open_index()
        self.assertIsNone(store.reserve(self.tokens[:681], 512))
        first = store.reserve(self.tokens[:681], 640)
        self.assertIsNone(store.match(self.tokens))
        self.assertIsNone(store.reserve(self.tokens[:682], 640))
        with self.assertRaises(RuntimeError):
            store.publish([0], (first,))
        with self.assertRaises(RuntimeError):
            store.publish([0, 1], (Entry("wrong", 640, 0),))
        self.assertFalse(self.config.manifest.exists())
        store.publish([1, 0], (first,))
        self.assertIsNone(store.match(self.tokens[:640]))
        self.assertIsNone(store.match([1] + self.tokens[1:]))
        self.assertEqual(store.match(self.tokens), (first.key, 640))
        second = store.reserve(self.tokens[:1290], 1280)
        self.assertEqual(second.first_page, first.blocks)
        self.assertEqual(store.match(self.tokens), (first.key, 640))
        store.publish([0, 1], (second,))
        self.assertEqual(store.match(self.tokens), (second.key, 1280))
        self.assertIsNone(store.reserve(self.tokens, 2048))
        store.close()
        read_only = DynamicConfig(self.options | dict(write_back=False), "model")
        reopened = self.open_index(read_only)
        self.assertEqual(reopened.match(self.tokens), (second.key, 1280))
        self.assertIsNone(reopened.candidate(self.tokens[:400]))

    def test_interrupted_publish_preserves_previous_manifest(self):
        store = self.open_index()
        first = store.reserve(self.tokens[:140], 128)
        store.publish([0, 1], (first,))
        second = store.reserve(self.tokens[:640], 640)
        with patch.object(Path, "replace", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                store.publish([0, 1], (second,))
        self.assertEqual(store.match(self.tokens), (first.key, 128))
        store.close()
        reloaded = self.open_index()
        self.assertEqual(reloaded.pages, first.blocks)

    def test_corrupt_index_and_changed_layout_are_rejected(self):
        store = self.open_index()
        first = store.reserve(self.tokens[:140], 128)
        store.publish([0, 1], (first,))
        store.close()
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.open_index(DynamicConfig(self.options, "other"))
        with self.assertRaisesRegex(ValueError, "missing"):
            DynamicShard(self.config, 0, {})
        data = json.loads(self.config.manifest.read_bytes())
        data["entries"][0]["first_page"] += 1
        self.config.manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "extent"):
            self.open_index()

    def test_shard_rejects_malformed_input_and_restarts(self):
        shard = DynamicShard(self.config, 1, {"layout": 1})
        self.addCleanup(shard.close)
        self.assertEqual(shard.file.stat().st_size, 100*PAGE)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            shard.write(Entry("key", 128, 0), [b"x"])
        with self.assertRaisesRegex(ValueError, "outside"):
            shard.write(Entry("key", 128, 90), [])
        shard.close()
        with self.assertRaisesRegex(ValueError, "incompatible"):
            DynamicShard(self.config, 1, {"layout": 0})

    @unittest.skipUnless(os.name == "posix", "Linux worker locks")
    def test_one_active_writer_per_rank(self):
        store = self.open_index()
        with self.assertRaisesRegex(RuntimeError, "already in use"):
            self.open_index()
        shard = DynamicShard(self.config, 0, {})
        self.addCleanup(shard.close)
        with self.assertRaisesRegex(RuntimeError, "already in use"):
            DynamicShard(self.config, 0, {})
        self.assertFalse(store.entries)

    def test_private_or_unsupported_requests_are_never_admitted(self):
        values = dict(prompt_token_ids=[1], cache_salt=None, mm_features=[], lora_request=None,
                      prompt_embeds=None, num_preemptions=0)
        self.assertTrue(eligible(SimpleNamespace(**values)))
        for override in [dict(cache_salt="private"), dict(cache_salt=""), dict(num_preemptions=1),
                         dict(lora_request=1), dict(prompt_embeds=object()), dict(mm_features=[1]),
                         dict(prompt_token_ids=[])]:
            self.assertFalse(eligible(SimpleNamespace(**(values | override))))
