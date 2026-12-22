import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from superload.integrations.dynamic import DynamicConfig, DynamicIndex


class WriteBudgetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.options = dict(path=tmp.name, dynamic_store_mib=512, snapshot_stride=128)
        if os.name != "posix":
            lock = patch("superload.integrations.dynamic.exclusive", side_effect=lambda p: p.open("a+b"))
            lock.start()
            self.addCleanup(lock.stop)

    def open(self, **opts):
        store = DynamicIndex(DynamicConfig(self.options | opts, "model"))
        self.addCleanup(store.close)
        return store

    def test_two_in_one_batch_and_multiple_probes(self):
        store = self.open(write_budget_mib=83, async_write_mib=128)
        short, long = [1] * 129, [2] * 2049
        self.assertIsNotNone(store.candidate(long))
        self.assertIsNotNone(store.candidate(long))
        self.assertIsNone(store.reserve(long, 128))
        self.assertEqual(store.reserved_mib, 0)
        a = store.reserve(short, 128)
        self.assertIsNone(store.reserve(short, 128))
        b = store.reserve(long, 2048)
        self.assertEqual(store.reserved_mib, 83)
        self.assertIsNone(store.candidate([3] * 129))
        store.acknowledge((1,), (a, b))
        store.acknowledge((0,), (a, b))
        self.assertEqual(store.reserved_mib, 83)
        self.assertIsNone(store.reserve([4] * 129, 128))
        self.assertEqual(store.match(long), (b.key, 2048))

    def test_padding_and_smaller_followup(self):
        store = self.open(write_budget_mib=50)
        self.assertIsNone(store.reserve([1] * 2048, 2048))
        self.assertEqual(store.reserve([1] * 128, 128).blocks, 32)
        self.assertEqual(store.reserved_mib, 32)

    def test_failed_publish_does_not_refund_and_reopen_resets(self):
        store = self.open(write_budget_mib=51)
        e = store.reserve([4] * 2049, 2048)
        with patch.object(Path, "replace", side_effect=OSError):
            with self.assertRaises(OSError):
                store.publish((0, 1), (e,))
        self.assertEqual(store.reserved_mib, 51)
        store.publish((0, 1), (e,))
        store.close()
        next_run = self.open(write_budget_mib=51)
        self.assertEqual((next_run.pages, next_run.reserved_mib), (51, 0))
        self.assertIsNotNone(next_run.reserve([2] * 2049, 2048))

    def test_no_writes_and_bad_options(self):
        store = self.open(write_budget_mib=0)
        self.assertIsNone(store.candidate([2] * 128))
        for option in (None, False, -1, 1.2, "1"):
            with self.assertRaisesRegex(ValueError, "write_budget_mib"):
                DynamicConfig(self.options | dict(write_budget_mib=option), "model")
        with self.assertRaisesRegex(ValueError, "write_budget_mib"):
            DynamicConfig(self.options | dict(write_back=False, write_budget_mib=10), "model")
