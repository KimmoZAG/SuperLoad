import unittest
from threading import Event, current_thread
from types import SimpleNamespace
from unittest.mock import patch

from superload.integrations.dynamic import Entry
from superload.integrations.writeback import SnapshotWriter, pipeline_enabled


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.batch = [(Entry(key, 4096, 71 * i), SimpleNamespace(request_id=key))
                      for i, key in enumerate("ab")]
        size = patch("superload.integrations.writeback.payload_bytes", return_value=4)
        size.start()
        self.addCleanup(size.stop)

    def writer(self, persist):
        writer = SnapshotWriter(SimpleNamespace(write=persist), 142, pipeline=True)
        self.addCleanup(writer.close)
        return writer

    def test_overlaps_next_download_but_publishes_one_ordered_batch(self):
        writing, release = Event(), Event()
        data = bytearray(b"1111")
        saved = []
        caller = current_thread()

        def persist(entry, parts):
            self.assertIsNot(current_thread(), caller)
            writing.set()
            self.assertTrue(release.wait(5))
            saved.append((entry.first_page, b"".join(parts)))

        def download(transfer):
            self.assertIs(current_thread(), caller)
            if transfer.request_id == "b":
                self.assertTrue(writing.wait(5))
                data[:] = b"2222"
            return [memoryview(data)]

        writer = self.writer(persist)
        try:
            writer.stage(self.batch, download)
            data[:] = b"3333"
            self.assertIsNone(writer.poll())
            with self.assertRaises(RuntimeError):
                writer.stage(self.batch, download)
        finally:
            release.set()
        writer.pending.result(timeout=5)
        self.assertEqual([e["request_id"] for _, e in writer.poll()], ["a", "b"])
        self.assertEqual(saved, [(0, b"1111"), (71, b"2222")])
        self.assertIsNone(writer.poll())

    def test_disk_failure_blocks_following_entry(self):
        attempted = []

        def fail(entry, parts):
            attempted.append(entry.first_page)
            raise OSError("disk full")

        writer = self.writer(fail)
        writer.stage(self.batch, lambda _: [b"1234"])
        with self.assertRaises(OSError):
            writer.pending.result(timeout=5)
        with self.assertRaises(OSError):
            writer.poll()
        with self.assertRaises(OSError):
            writer.close()
        self.assertEqual(attempted, [0])

    def test_short_second_download_cannot_publish_first(self):
        saved = []
        writer = self.writer(lambda e, _: saved.append(e.first_page))
        with self.assertRaises(ValueError):
            writer.stage(self.batch, lambda t: [b"1234" if t.request_id == "a" else b"x"])
        writer.pending.result(timeout=5)
        with self.assertRaises(RuntimeError):
            writer.poll()
        writer.close()
        self.assertEqual(saved, [0])

    def test_budget_checked_before_any_side_effect(self):
        writer = self.writer(lambda *_: self.fail())
        with self.assertRaises(ValueError):
            writer.stage(self.batch * 2, lambda _: self.fail())
        self.assertIsNone(writer.pending)

    def test_controls(self):
        self.assertFalse(pipeline_enabled({}, "dynamic"))
        opts = dict(pipeline_writes=True, async_write_mib=142)
        self.assertTrue(pipeline_enabled(opts, "dynamic"))
        for mode, update in [("seed", {}), ("dynamic", {"pipeline_writes": 1}),
                             ("dynamic", {"write_back": False}), ("dynamic", {"async_write_mib": 0})]:
            with self.assertRaises(ValueError):
                pipeline_enabled(opts | update, mode)
