import ctypes
import tempfile
import unittest
from pathlib import Path
from threading import Event

from superload import CPU, Geometry, ReloadScheduler
from superload.integrations.hybrid import split_pages, PAGE


class Recorder(CPU):
    def __init__(self):
        self.writes = []

    def upload(self, dest, source, size):
        self.writes.append((dest, size))
        super().upload(dest, source, size)


class TestSpanUpload(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "kv.bin"
        self.src = [bytes([i + 1]) * PAGE for i in range(6)]
        self.path.write_bytes(b"".join(self.src))
        self.storage = ctypes.create_string_buffer(6 * PAGE + 2)
        self.addr = ctypes.addressof(self.storage) + 1
        self.device = Recorder()
        self.geometry = Geometry(layers=1, heads=1, head_dim=1, tokens=PAGE // 2, dtype_bytes=1)

    def scheduler(self, **options):
        return ReloadScheduler(self.path, geometry=self.geometry, device=self.device, **options)

    def test_original_boundaries_even_for_adjacent_allocations(self):
        lengths = [24576, 3 * PAGE, 2 * PAGE, PAGE - 24576]
        spans = [(self.addr + sum(lengths[:i]), n) for i, n in enumerate(lengths)]
        pages = [4, 0, 1, 3, 1, 2]
        expected = b"".join(self.src[p] for p in pages)
        with self.scheduler(chunk_pages=6) as scheduler:
            old = scheduler.submit_scattered(pages, split_pages(spans)).result(timeout=10)
            original_count = len(self.device.writes)
            self.assertEqual(ctypes.string_at(self.addr, len(expected)), expected)
            ctypes.memset(self.addr, 0, len(expected))
            self.device.writes.clear()
            new = scheduler.submit_spans(pages, spans).result(timeout=10)
        self.assertEqual(self.device.writes, spans)
        self.assertGreater(original_count, len(spans))
        self.assertEqual(self.storage.raw, b"\0" + expected + b"\0")
        self.assertEqual((old.bytes_copied, old.storage_bytes), (new.bytes_copied, new.storage_bytes))

    def test_multi_reader_partial_last_chunk_and_scatter_order(self):
        pages = [5, 2, 0, 1, 3, 4]
        spans = [(self.addr + PAGE, 5 * PAGE), (self.addr, PAGE)]
        with self.scheduler(chunk_pages=4, read_workers=2, first_chunk_pages=2, short_pages=1) as s:
            future = s.submit_spans(iter(pages), iter(spans))
            future.result(timeout=10)
        expected = b"".join(self.src[p] for p in [4, 5, 2, 0, 1, 3])
        self.assertEqual(self.storage.raw, b"\0" + expected + b"\0")
        self.assertCountEqual(self.device.writes, [(self.addr + PAGE, 2 * PAGE),
                                                   (self.addr + 3 * PAGE, 3 * PAGE),
                                                   (self.addr, PAGE)])

    def test_span_validation(self):
        x = self.addr
        with self.scheduler() as s:
            for spans in ([], [(x, PAGE - 1)], [(x, PAGE + 1)], [(0, PAGE)], [(x, 0), (x, PAGE)],
                          [(x, PAGE - 1), (x + 1, 1)]):
                with self.subTest(spans=spans), self.assertRaises(ValueError):
                    s.submit_spans([1], spans)
            with self.assertRaises(ValueError):
                s.submit_spans([], [])
            with self.assertRaisesRegex(ValueError, "outside"):
                s.submit_spans([6], [(x, PAGE)])

    def test_overlap_and_failure_release(self):
        entered, release = Event(), Event()
        actual = self.device.upload

        def fail(dest, source, size):
            entered.set()
            release.wait(5)
            raise OSError("mock transfer failed")

        self.device.upload = fail
        with self.scheduler(chunk_pages=2) as s:
            f = s.submit_spans([1, 2], [(self.addr, 2 * PAGE)])
            try:
                self.assertTrue(entered.wait(5))
                with self.assertRaisesRegex(ValueError, "outstanding"):
                    s.submit([3], self.addr + PAGE)
            finally:
                release.set()
            with self.assertRaisesRegex(OSError, "mock transfer"):
                f.result(timeout=10)
            self.device.upload = actual
            s.submit_spans([0], [(self.addr, PAGE)]).result(timeout=10)
        self.assertEqual(ctypes.string_at(self.addr, PAGE), self.src[0])
