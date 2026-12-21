import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from threading import Event
from unittest.mock import patch

from superload import CPU, Geometry, ReloadScheduler
from superload.schemes.local import LocalSource


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.geometry = Geometry(layers=1, heads=1, head_dim=1, tokens=2048, dtype_bytes=1)
        self.page_bytes = self.geometry.page_bytes
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        self.file = Path(directory) / "kv.bin"
        self.file.write_bytes(self.expected(range(32)))
        self.device = stack.enter_context(CPU())
        self.destination = stack.enter_context(self.device.allocate(32 * self.page_bytes))

    def expected(self, pages):
        return b"".join(bytes([page + 1]) * self.page_bytes for page in pages)

    def scheduler(self, **options):
        return ReloadScheduler(self.file, geometry=self.geometry, device=self.device, chunk_pages=2, **options)

    def test_lru_mixed_hits_eviction_and_reopened_files(self):
        with self.assertRaises(ValueError):
            self.scheduler(host_cache_pages=-1)
        with self.scheduler(host_cache_pages=2) as scheduler:
            for pages, cached in [([3, 5], 0), ([3, 7], 1), ([7, 3], 2), ([5, 7], 1)]:
                result = scheduler.submit(pages, self.destination).result(timeout=3)
                self.assertEqual(result.cached_pages, cached)
                self.assertEqual(result.storage_bytes, (len(pages)-cached)*self.page_bytes)
                self.assertEqual(self.device.download(self.destination, result.bytes_copied), self.expected(pages))
        with self.scheduler(host_cache_pages=2) as scheduler:
            self.assertEqual(scheduler.submit([7], self.destination).result(timeout=3).cached_pages, 0)

    def test_parallel_cached_reads_do_not_publish_partial_data(self):
        with self.scheduler(host_cache_pages=32, read_workers=3) as scheduler:
            with patch("superload.schemes.host_cache.read_spans", side_effect=EOFError("fault")):
                with self.assertRaises(EOFError):
                    scheduler.submit([1, 2], self.destination).result(timeout=3)
            pages = (1, 2, 3, 4, 1, 2, 5, 6, 7, 8)
            result = scheduler.submit(pages, self.destination).result(timeout=3)
            self.assertEqual(result.storage_bytes, (len(pages)-result.cached_pages)*self.page_bytes)
            self.assertGreaterEqual(result.storage_bytes, 8*self.page_bytes)
            result = scheduler.submit(tuple(reversed(pages)), self.destination).result(timeout=3)
            self.assertEqual(result.cached_pages, len(pages))
            self.assertEqual(result.storage_bytes, 0)
            self.assertEqual(self.device.download(self.destination, result.bytes_copied), self.expected(reversed(pages)))

    def test_parallel_reads_wait_for_out_of_order_completion_and_drain_on_fault(self):
        for fail in (True, False):
            tail, release = Event(), Event()
            read = LocalSource.read

            def gate(source, pages):
                if pages[0] == 0:
                    if not release.wait(5):
                        raise TimeoutError("head blocked")
                if pages[0] == 4:
                    tail.set()
                    if fail:
                        raise OSError("tail failed")
                return read(source, pages)

            with patch.object(LocalSource, "read", gate), self.scheduler(read_workers=2) as scheduler:
                pages = tuple(range(6))
                spans = [[(self.destination + p*self.page_bytes, self.page_bytes)] for p in pages]
                future = scheduler.submit_scattered(pages, spans)
                try:
                    self.assertTrue(tail.wait(3))
                    self.assertFalse(future.done())
                    with self.assertRaises(ValueError):
                        scheduler.submit([0], self.destination)
                finally:
                    release.set()
                if fail:
                    with self.assertRaisesRegex(OSError, "tail failed"):
                        future.result(timeout=3)
                    future = scheduler.submit(pages[:4], self.destination)
                    pages = pages[:4]
                result = future.result(timeout=3)
                self.assertEqual(result.storage_bytes, len(pages)*self.page_bytes)
                self.assertEqual(self.device.download(self.destination, result.bytes_copied), self.expected(pages))

    def test_limit_read_concurrency_to_staging_slots(self):
        for options in (dict(read_workers=0), dict(read_workers=4), dict(policy="fifo", read_workers=2)):
            with self.assertRaises(ValueError):
                self.scheduler(**options)

    def test_policies_process_late_arrivals_on_identical_backends(self):
        for policy in ("fifo", "superload"):
            with self.subTest(policy=policy):
                started, release = Event(), Event()
                read = LocalSource.read

                def gate(source, pages):
                    if pages[0] == 0:
                        started.set()
                        if not release.wait(3):
                            raise TimeoutError("test did not release the first read")
                    return read(source, pages)

                with patch.object(LocalSource, "read", gate), self.scheduler(policy=policy) as scheduler:
                    large = scheduler.submit(range(12), self.destination)
                    try:
                        self.assertTrue(started.wait(3))
                        short = [scheduler.submit([page], self.destination + page * self.page_bytes)
                                 for page in (12, 13, 14)]
                    finally:
                        release.set()
                    large_done = large.result(timeout=3)
                    for future in short:
                        low_done = future.result(timeout=3)
                        if policy == "superload":
                            self.assertLess(low_done.ready_ns, large_done.ready_ns)
                        else:
                            self.assertGreater(low_done.ready_ns, large_done.ready_ns)
                self.assertEqual(self.device.download(self.destination, 15 * self.page_bytes), self.expected(range(15)))

    def test_notification_waits_for_final_copy_and_preserves_page_order(self):
        copying, release, notified = Event(), Event(), Event()
        pages = (5, 3, 3, 2)
        copy = self.device.upload
        last_chunk = self.destination + 2 * self.page_bytes
        seen = []

        def gate(dest, source, size):
            if dest == last_chunk:
                copying.set()
                if not release.wait(3):
                    raise TimeoutError("test did not release final copy")
            copy(dest, source, size)

        def completed(future):
            seen.append((future.result(), self.device.download(self.destination, len(pages) * self.page_bytes)))
            notified.set()

        with patch.object(self.device, "upload", gate), self.scheduler() as scheduler:
            future = scheduler.submit(pages, self.destination)
            future.add_done_callback(completed)
            try:
                self.assertTrue(copying.wait(3))
                self.assertFalse(future.done())
                self.assertFalse(notified.is_set())
            finally:
                release.set()
            self.assertTrue(notified.wait(3))
            self.assertEqual(seen[0][0], future.result(timeout=3))
            self.assertEqual(seen[0][0].bytes_copied, len(pages) * self.page_bytes)
            self.assertEqual(seen[0][1], self.expected(pages))

    def test_bounds_outstanding_and_rejects_overlapping_targets(self):
        with self.scheduler(max_requests=2) as scheduler:
            started, release = Event(), Event()
            copy = self.device.upload

            def gate(dest, source, size):
                started.set()
                if not release.wait(3):
                    raise TimeoutError("test did not release the copy")
                copy(dest, source, size)

            with patch.object(self.device, "upload", gate):
                first = scheduler.submit([0, 1], self.destination)
                try:
                    self.assertTrue(started.wait(3))
                    with self.assertRaisesRegex(ValueError, "overlaps"):
                        scheduler.submit([2], self.destination + self.page_bytes)
                    second = scheduler.submit([2], self.destination + 2 * self.page_bytes)
                    with self.assertRaises(BufferError):
                        scheduler.submit([3], self.destination + 3 * self.page_bytes)
                    with self.assertRaisesRegex(ValueError, "outside"):
                        scheduler.submit([32], self.destination + 3 * self.page_bytes)
                finally:
                    release.set()
                first.result(timeout=3)
                second.result(timeout=3)
        with self.assertRaisesRegex(RuntimeError, "not open"):
            scheduler.submit([0], self.destination)

    def test_read_and_copy_failures_leave_capacity_for_other_requests(self):
        read = LocalSource.read
        copy = self.device.upload

        def fail_read(source, pages):
            if pages[0] == 0:
                raise OSError("injected read failure")
            return read(source, pages)

        def fail_copy(dest, source, size):
            if dest == self.destination + self.page_bytes:
                raise RuntimeError("injected write failure")
            copy(dest, source, size)

        with patch.object(LocalSource, "read", fail_read), patch.object(self.device, "upload", fail_copy):
            with self.scheduler() as scheduler:
                first = scheduler.submit([0], self.destination)
                second = scheduler.submit([1], self.destination + self.page_bytes)
                third = scheduler.submit([2], self.destination + 2 * self.page_bytes)
                with self.assertRaisesRegex(OSError, "read failure"):
                    first.result(timeout=3)
                with self.assertRaisesRegex(RuntimeError, "write failure"):
                    second.result(timeout=3)
                self.assertEqual(third.result(timeout=3).pages, 1)
                retry = scheduler.submit([3], self.destination)
            self.assertEqual(retry.result(timeout=3).pages, 1)
        self.assertEqual(self.device.download(self.destination, self.page_bytes), self.expected([3]))

    def test_read_failure_drains_a_copy_before_releasing_destination(self):
        copying, failed, release = Event(), Event(), Event()
        read = LocalSource.read
        copy = self.device.upload

        def fail_second_read(source, pages):
            if pages[0] == 2:
                if not copying.wait(3):
                    raise TimeoutError("test did not start the copy")
                failed.set()
                raise OSError("second chunk failed")
            return read(source, pages)

        def gate_copy(dest, source, size):
            if not release.is_set():
                copying.set()
                if not release.wait(3):
                    raise TimeoutError("test did not release the copy")
            copy(dest, source, size)

        with patch.object(LocalSource, "read", fail_second_read), patch.object(self.device, "upload", gate_copy):
            with self.scheduler() as scheduler:
                request = scheduler.submit(range(4), self.destination)
                try:
                    self.assertTrue(failed.wait(3))
                    self.assertFalse(request.done())
                    with self.assertRaisesRegex(ValueError, "overlaps"):
                        scheduler.submit([4], self.destination)
                finally:
                    release.set()
                with self.assertRaisesRegex(OSError, "second chunk failed"):
                    request.result(timeout=3)
                scheduler.submit([4], self.destination).result(timeout=3)
        self.assertEqual(self.device.download(self.destination, self.page_bytes), self.expected([4]))

    def test_scatter_writes_each_page_to_its_own_ordered_spans(self):
        half = self.page_bytes // 2
        source = b"".join(bytes([part]) * half for part in range(64))
        self.file.write_bytes(source)
        addresses = [self.destination + half * i for i in (3, 0, 1, 5)]
        with self.scheduler() as scheduler:
            with self.assertRaisesRegex(ValueError, "overlap"):
                scheduler.submit_scattered([1], [[(self.destination, half), (self.destination, half)]])
            future = scheduler.submit_scattered([4, 2],
                                                [[(addresses[0], half), (addresses[1], half)],
                                                 [(addresses[2], half), (addresses[3], half)]])
            self.assertEqual(future.result(timeout=3).bytes_copied, self.page_bytes * 2)
        self.assertEqual([self.device.download(address, half) for address in addresses],
                         [bytes([part]) * half for part in (8, 9, 4, 5)])

    def test_priority_burst_allows_high_requests_to_advance(self):
        started, release = Event(), Event()
        read = LocalSource.read
        reads = []

        def record(source, pages):
            reads.append(pages[0])
            if pages[0] == 0:
                started.set()
                if not release.wait(3):
                    raise TimeoutError("test did not release the first read")
            return read(source, pages)

        with patch.object(LocalSource, "read", record), self.scheduler(priority_burst=2) as scheduler:
            large = scheduler.submit(range(16), self.destination)
            try:
                self.assertTrue(started.wait(3))
                short = [scheduler.submit([page], self.destination + page * self.page_bytes)
                         for page in range(16, 22)]
            finally:
                release.set()
            for future in [large, *short]:
                future.result(timeout=3)
        self.assertEqual(reads[:4], [0, 16, 17, 2])

    def test_variable_chunks_expand_after_short_h2d_and_reset_when_idle(self):
        started, release_first = Event(), Event()
        copying_short, release_short, body_read = Event(), Event(), Event()
        read = LocalSource.read
        upload = self.device.upload
        reads = []

        def record(source, pages):
            reads.append(tuple(pages))
            if pages[0] == 0 and not release_first.is_set():
                started.set()
                if not release_first.wait(3):
                    raise TimeoutError("test did not release first read")
            if pages[0] < 24 and copying_short.is_set() and not release_short.is_set():
                body_read.set()
            return read(source, pages)

        def gate(dest, source, size):
            if dest == self.destination + 24 * self.page_bytes:
                copying_short.set()
                if not release_short.wait(3):
                    raise TimeoutError("test did not release short copy")
            upload(dest, source, size)

        with patch.object(LocalSource, "read", record), patch.object(self.device, "upload", gate):
            with self.scheduler(first_chunk_pages=1, tail_chunk_pages=8) as scheduler:
                large = scheduler.submit(range(24), self.destination)
                try:
                    self.assertTrue(started.wait(3))
                    short = scheduler.submit([24, 25], self.destination + 24 * self.page_bytes)
                    release_first.set()
                    self.assertTrue(copying_short.wait(3))
                    self.assertTrue(body_read.wait(3))
                    self.assertFalse(short.done())
                    self.assertTrue(all(len(pages) <= 2 for pages in reads))
                finally:
                    release_first.set()
                    release_short.set()
                short.result(timeout=3)
                large.result(timeout=3)
                self.assertEqual(len(reads[0]), 1)
                self.assertTrue(any(len(pages) == 8 for pages in reads))
                reads.clear()
                scheduler.submit(range(12), self.destination).result(timeout=3)
                self.assertEqual(len(reads[0]), 1)
                self.assertTrue(all(len(pages) <= 2 for pages in reads))
        self.assertEqual(self.device.download(self.destination, 26 * self.page_bytes),
                         self.expected(range(26)))

    def test_variable_chunks_must_fit_buffer_capacity(self):
        with self.assertRaisesRegex(ValueError, "fit"):
            self.scheduler(first_chunk_pages=1, tail_chunk_pages=8, buffer_pages=4)
        with self.assertRaises(ValueError):
            self.scheduler(first_chunk_pages=0)

    def test_progressive_chunks_shrink_per_arrival_and_resume_after_two_quiet_reads(self):
        first_read, release_first = Event(), Event()
        read = LocalSource.read
        reads = []

        def record(source, pages):
            reads.append(tuple(pages))
            if pages[0] == 0:
                first_read.set()
                if not release_first.wait(3):
                    raise TimeoutError("test did not release first read")
            return read(source, pages)

        with patch.object(LocalSource, "read", record), ReloadScheduler(
                self.file, geometry=self.geometry, device=self.device,
                chunk_pages=8, min_chunk_pages=2, short_pages=1) as scheduler:
            large = scheduler.submit(range(30), self.destination)
            try:
                self.assertTrue(first_read.wait(3))
                low = [scheduler.submit([page], self.destination + page * self.page_bytes) for page in (30, 31)]
            finally:
                release_first.set()
            for future in (large, *low):
                future.result(timeout=3)
        self.assertEqual([len(pages) for pages in reads if pages[0] < 30], [8, 2, 2, 8, 8, 2])
        self.assertEqual(self.device.download(self.destination, 32 * self.page_bytes), self.expected(range(32)))

    def test_late_short_request_restores_body_size_until_its_copy_finishes(self):
        first_read, release_first = Event(), Event()
        tail_read, release_tail = Event(), Event()
        late_copy, release_late, body_read = Event(), Event(), Event()
        read, upload = LocalSource.read, self.device.upload
        reads = []

        def record(source, pages):
            reads.append(tuple(pages))
            if pages[0] < 24 and release_tail.is_set():
                body_read.set()
            if pages[0] == 0:
                first_read.set()
                if not release_first.wait(3):
                    raise TimeoutError("test did not release first read")
            if len(pages) == 8 and not tail_read.is_set():
                tail_read.set()
                if not release_tail.wait(3):
                    raise TimeoutError("test did not release tail read")
            return read(source, pages)

        def gate(dest, source, size):
            if dest == self.destination + 25 * self.page_bytes:
                late_copy.set()
                if not release_late.wait(3):
                    raise TimeoutError("test did not release late short copy")
            upload(dest, source, size)

        with patch.object(LocalSource, "read", record), patch.object(self.device, "upload", gate):
            with self.scheduler(first_chunk_pages=1, tail_chunk_pages=8) as scheduler:
                high = scheduler.submit(range(24), self.destination)
                try:
                    self.assertTrue(first_read.wait(3))
                    low = scheduler.submit([24], self.destination + 24 * self.page_bytes)
                    release_first.set()
                    self.assertTrue(tail_read.wait(3))
                    boundary = len(reads)
                    late = scheduler.submit([25], self.destination + 25 * self.page_bytes)
                    release_tail.set()
                    self.assertTrue(late_copy.wait(3))
                    self.assertTrue(body_read.wait(3))
                    self.assertFalse(late.done())
                    self.assertTrue(all(len(pages) <= 2 for pages in reads[boundary:]))
                finally:
                    release_first.set()
                    release_tail.set()
                    release_late.set()
                for future in (high, low, late):
                    future.result(timeout=3)
        self.assertEqual(self.device.download(self.destination, 26 * self.page_bytes),
                         self.expected(range(26)))
