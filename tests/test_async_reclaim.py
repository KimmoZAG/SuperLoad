import os
import tempfile
import unittest
from threading import Event
from unittest.mock import patch

from superload.integrations.dynamic import DynamicConfig, DynamicIndex


def prompt(n):
    return [n] * 2049


@unittest.skipUnless(os.name == "posix", "Linux file and directory semantics")
class AsyncReclaimTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.opts = dict(path=tmp.name, dynamic_store_mib=153, async_reclaim_mib=102,
                         eviction="fifo", async_write_mib=153)
        self.cfg = DynamicConfig(self.opts, "test")
        self.index = index = DynamicIndex(self.cfg)
        self.addCleanup(index.close)
        self.initial = tuple(index.reserve(prompt(n), 2048) for n in range(3))
        index.publish((0, 1), self.initial)

    def test_slow_fsync_reads_survive_and_pages_stay_charged(self):
        index = self.index
        started, release = Event(), Event()
        original = index._commit

        def delayed(entries):
            started.set()
            if not release.wait(5):
                raise TimeoutError()
            original(entries)

        with patch.object(index, "_commit", delayed):
            try:
                self.assertIsNone(index.reserve(prompt(3), 2048))
                self.assertTrue(started.wait(2))
                self.assertEqual(index.pages, 153)
                self.assertFalse(index.poll_reclaim())
                self.assertFalse(index.pending)
                self.assertIsNone(index.match(prompt(0)))
                self.assertIsNone(index.match(prompt(1)))
                self.assertEqual(index.match(prompt(2))[0], self.initial[2].key)
                self.assertIsNone(index.reserve(prompt(4), 2048))
            finally:
                release.set()
            index.reclaiming[0].result(timeout=3)
        self.assertTrue(index.poll_reclaim())
        self.assertEqual((index.pages, index.pool.reclaimed), (51, 102))
        self.assertEqual(index.reserve(prompt(5), 2048).first_page, 0)
        self.assertEqual(index.reserve(prompt(6), 2048).first_page, 51)
        self.assertIsNone(index.reserve(prompt(7), 2048))
        self.assertIsNone(index.reclaiming)
        saved = tuple(index.pending.values())
        index.acknowledge((1,), saved)
        index.acknowledge((0,), saved)
        self.assertEqual(len(index.entries), 3)

    def test_error_is_sticky_and_shutdown_releases_lock(self):
        index = self.index
        with patch.object(index, "_commit", side_effect=OSError("fsync")):
            self.assertIsNone(index.reserve(prompt(3), 2048))
            with self.assertRaises(OSError):
                index.reclaiming[0].result(timeout=3)
        with self.assertRaises(OSError):
            index.reserve(prompt(4), 2048)
        self.assertEqual(index.pages, 153)
        with self.assertRaises(OSError):
            index.close()
        restored = DynamicIndex(self.cfg)
        self.addCleanup(restored.close)
        self.assertEqual(tuple(restored.entries.values()), self.initial)

    def test_close_drains_and_pinned_spans_reduce_target(self):
        self.index.pool.pin("reader", self.initial[1].key)
        self.assertIsNone(self.index.reserve(prompt(3), 2048))
        self.index.close()
        restored = DynamicIndex(self.cfg)
        self.addCleanup(restored.close)
        self.assertEqual(tuple(restored.entries.values()), self.initial[1:])

    def test_options(self):
        for opts in (dict(eviction="append"), dict(async_reclaim_mib=True),
                     dict(async_reclaim_mib=154), dict(async_reclaim_mib=-1),
                     dict(reclaim_low_mib=103), dict(reclaim_low_mib=True)):
            with self.assertRaises(ValueError):
                DynamicConfig(self.opts | opts, "test")

    def test_prepares_gap_after_both_acks_and_protects_new_and_reading(self):
        self.index.close()
        # Use a fresh store to observe crossing the threshold exactly.
        with tempfile.TemporaryDirectory() as folder:
            cfg = DynamicConfig(self.opts | dict(path=folder, reclaim_low_mib=51), "test")
            index = DynamicIndex(cfg)
            try:
                first, middle = (index.reserve(prompt(n), 2048) for n in (1, 2))
                index.publish((0, 1), (first, middle))
                self.assertIsNone(index.reclaiming)
                index.pool.pin("reader", first.key)
                last = index.reserve(prompt(3), 2048)
                index.acknowledge((1,), (last,))
                self.assertIsNone(index.reclaiming)
                index.acknowledge((0,), (last,))
                self.assertEqual(tuple(index.entries.values()), (first, last))
                index.reclaiming[0].result(timeout=3)
                self.assertEqual(index.reserve(prompt(4), 2048).first_page, middle.first_page)
                self.assertEqual((index.early_reclaims, index.reclaim_skips), (1, 0))
            finally:
                index.close()

    def test_never_retires_a_freshly_published_batch(self):
        self.index.close()
        with tempfile.TemporaryDirectory() as folder:
            cfg = DynamicConfig(self.opts | dict(path=folder, reclaim_low_mib=51), "test")
            index = DynamicIndex(cfg)
            try:
                entries = tuple(index.reserve(prompt(n), 2048) for n in range(3))
                index.publish((0, 1), entries)
                self.assertIsNone(index.reclaiming)
                self.assertEqual(tuple(index.entries.values()), entries)
            finally:
                index.close()
