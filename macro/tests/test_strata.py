import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from superload.integrations.strata_cache import FilePage, Prefill, StrataHost, TransientPrefixes, form_batch
from superload.integrations.strata_store import StrataStore


class StrataTest(unittest.TestCase):
    def test_fifo_head_shared_prefix_and_balanced_batch(self):
        queue = [Prefill("head", frozenset({0, 1}), 1),
                 Prefill("more-io", frozenset({2, 3}), 1),
                 Prefill("compute", frozenset(), 1000),
                 Prefill("shared", frozenset({0, 1}), 1)]
        self.assertEqual([item.request_id for item in form_batch(queue, 3)],
                         ["head", "shared", "compute"])
        self.assertEqual([item.request_id for item in form_batch(queue[:2], 2)],
                         ["head", "more-io"])

    def test_delay_hit_requires_still_unavailable_shared_pages(self):
        pending = TransientPrefixes(128, 100)
        pending.mark((b"available", b"shared", b"other"), 128)
        self.assertTrue(pending.should_defer((b"available", b"shared", b"different"), 128))
        self.assertFalse(pending.should_defer((b"available", b"shared", b"different"), 256))
        self.assertFalse(pending.should_defer((b"available", b"unrelated"), 0))

    def test_prefetch_shares_page_and_preserves_leased_storage(self):
        with TemporaryDirectory() as root:
            file = Path(root, "kv.bin")
            file.write_bytes(b"aaaabbbbcccc")
            pages = tuple(FilePage(i, file, i) for i in range(3))
            host = StrataHost(4, 2, "buffered", read_pages=1)
            self.addCleanup(host.close)
            host.prepare("a", pages[:2])
            host.prepare("b", pages[1:])
            self.assertEqual(host.select("a", policy="best_effort"), ())
            self.assertEqual(host.select("a", policy="timeout", timeout=0), ())
            self.assertIsNone(host.select("a", policy="wait_complete"))
            self._wait_for(host, "a", 2)
            transfer = host.claim("a", pages[:2])
            self.assertEqual(transfer.counters["fetched_pages"], 2)
            self.assertEqual(host.ready("b"), pages[1:2])
            host.dispatch()
            self.assertEqual(host.ready("b"), pages[1:2])
            host.release("a")
            self._wait_for(host, "b", 2)
            transfer = host.claim("b", pages[1:])
            self.assertEqual(transfer.counters["fetched_pages"], 1)
            host.release("b")

    def test_writeback_eviction_and_selective_writethrough(self):
        with TemporaryDirectory() as root:
            for policy in ("write_back", "write_through_selective"):
                store = StrataStore(root, 1, policy, 2, max_pending=1)
                self.addCleanup(store.close)
                self.assertIsNone(store.backup((b"a",), (1,)))
                store.observe((b"a",))
                store.observe((b"a",))
                backup = store.backup((b"a",), (1,), eviction=policy == "write_back")
                self.assertIsNotNone(backup)
                store.submit(backup)
                self.assertIsNone(store.locate(b"a"))
                backup.file.write_bytes(b"data")
                self.assertEqual(store.poll(set()), [(backup, True)])
                self.assertEqual(store.locate(b"a").page, 0)
                store.observe((b"b",))
                store.observe((b"b",))
                another = store.backup((b"b",), (2,), eviction=policy == "write_back")
                store.submit(another)
                another.file.write_bytes(b"data")
                store.poll({backup.file})
                self.assertIsNone(store.locate(b"a"))
                self.assertTrue(backup.file.is_file())
                store.poll(set())
                self.assertFalse(backup.file.exists())

    def _wait_for(self, host, key, count):
        until = time.monotonic() + 2
        while len(host.ready(key)) < count:
            host.dispatch()
            if time.monotonic() >= until:
                self.fail(f"Strata did not finish request {key}")
            time.sleep(0.001)
