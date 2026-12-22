import os
import tempfile
import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from superload.integrations.dynamic import DynamicConfig, DynamicIndex, Entry
from superload.integrations.writeback import SnapshotWriter


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.options = dict(path=tmp.name, dynamic_store_mib=1024, snapshot_stride=128)
        if os.name != "posix":
            lock = patch("superload.integrations.dynamic.exclusive", side_effect=lambda p: p.open("a+b"))
            lock.start()
            self.addCleanup(lock.stop)

    def index(self, **kwargs):
        index = DynamicIndex(DynamicConfig(self.options | kwargs, "model"))
        self.addCleanup(index.close)
        return index

    def test_controls_do_not_change_disk_identity(self):
        sync = DynamicConfig(self.options, "model")
        for bad in (-1, True, 3.1, "10"):
            for key in ("async_write_mib", "write_min_tokens"):
                with self.assertRaises(ValueError):
                    DynamicConfig(self.options | {key: bad}, "model")
        with self.assertRaises(ValueError):
            self.index(async_write_mib=1, write_back=False)
        index = self.index(write_min_tokens=4096, async_write_mib=142)
        self.assertEqual(index.config.header, sync.header)
        self.assertIsNone(index.candidate([1] * 4095))
        self.assertIsNotNone(index.reserve([2] * 4141, 4096))
        self.assertIsNotNone(index.reserve([3] * 4141, 4096))
        self.assertIsNone(index.reserve([4] * 4141, 4096))
        self.assertEqual(index.pages, 142)

    def test_split_rank_completion_and_restart(self):
        index = self.index(async_write_mib=128)
        tokens = list(range(4200))
        entry = index.reserve(tokens, 4096)
        index.acknowledge((1,), (entry,))
        self.assertIsNone(index.match(tokens))
        self.assertFalse(index.config.manifest.exists())
        for ranks in ((1,), (2,), (), (0, 0)):
            with self.assertRaises(RuntimeError):
                index.acknowledge(ranks, (entry,))
        with self.assertRaises(RuntimeError):
            index.acknowledge((0,), (Entry("other", 4096, 0),))
        with self.assertRaises(RuntimeError):
            index.reserve([2] * 4200, 4096)
        index.acknowledge((0,), (entry,))
        self.assertEqual(index.match(tokens), (entry.key, entry.tokens))
        self.assertFalse(index.acknowledged)
        index.close()
        reopened = self.index(write_back=False)
        self.assertEqual(reopened.match(tokens), (entry.key, entry.tokens))

    def test_unconfirmed_batch_cannot_be_restored(self):
        index = self.index(async_write_mib=128)
        first = index.reserve([1]*4100, 4096)
        index.acknowledge((1, 0), (first,))
        second = index.reserve([2]*4100, 4096)
        index.acknowledge((0,), (second,))
        index.close()
        reopened = self.index()
        self.assertIsNone(reopened.match([2]*4100))
        self.assertEqual(reopened.pages, first.blocks)
        self.assertEqual(reopened.candidate([3]*4100).first_page, second.first_page)


class HostBatchTests(unittest.TestCase):
    def setUp(self):
        self.entry = Entry("test", 4096, 0)
        self.batch = [(self.entry, SimpleNamespace(request_id="test"))]
        size = patch("superload.integrations.writeback.payload_bytes", return_value=4)
        size.start()
        self.addCleanup(size.stop)

    def writer(self, persist):
        writer = SnapshotWriter(SimpleNamespace(write=persist), 71)
        self.addCleanup(writer.close)
        return writer

    def test_caller_may_reuse_blocks_while_disk_is_busy(self):
        gate = Event()
        stored = []
        data = bytearray(b"safe")

        def persist(entry, parts):
            if not gate.wait(5):
                raise TimeoutError
            stored.append(b"".join(parts))

        writer = self.writer(persist)
        self.addCleanup(gate.set)
        writer.stage(self.batch, lambda _: [memoryview(data)])
        data[:] = b"xxxx"
        self.assertIsNone(writer.poll())
        with self.assertRaises(RuntimeError):
            writer.stage(self.batch, lambda _: [data])
        gate.set()
        writer.pending.result(timeout=5)
        entry, event = writer.poll()[0]
        self.assertEqual(entry, self.entry)
        self.assertEqual(event["snapshot_page"], self.entry.first_page)
        self.assertIsNone(writer.poll())
        self.assertEqual(stored, [b"safe"])

    def test_limits_precede_download_and_failed_copy_does_not_queue(self):
        writer = self.writer(lambda *_: self.fail())
        with self.assertRaises(ValueError):
            writer.stage(self.batch * 2, lambda _: self.fail())
        with self.assertRaises(ValueError):
            writer.stage(self.batch, lambda _: [b"x"])
        self.assertIsNone(writer.pending)

    def test_disk_failure_is_not_silenced_on_shutdown(self):
        def fail(*args):
            raise OSError("disk")

        writer = self.writer(fail)
        writer.stage(self.batch, lambda _: [b"1234"])
        with self.assertRaises(OSError):
            writer.pending.result(timeout=5)
        with self.assertRaises(OSError):
            writer.poll()
        with self.assertRaises(OSError):
            writer.close()
        with self.assertRaises(RuntimeError):
            writer.stage(self.batch, lambda _: [b"1234"])
