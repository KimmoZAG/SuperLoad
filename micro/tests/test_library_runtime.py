import ctypes as C
import tempfile
import unittest
from time import perf_counter_ns
from contextlib import ExitStack, contextmanager
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from superload import CPU, Geometry, ReloadScheduler
from superload.hardware.device import HostBuffer
from superload.hardware.scatter import DeviceScatter
from superload.runtime import ReadChunkPolicy
from superload.schemes.local import LocalSource
from superload.schemes.page_cache import PageCache


class ScatterCPU(CPU):
    def __init__(self):
        self.lib = SimpleNamespace(**{name: SimpleNamespace() for name in
                                   ("aclrtCreateStream", "aclrtDestroyStream", "aclrtSynchronizeStream",
                                    "aclrtSynchronizeDevice", "aclrtMemcpyAsync")})
        self.launches = []
        self.pending = ()
        self.launch_status = 0
        self.fail_sync = False

    def launch(self, cores, stream, payload, table, count):
        self.launches.append(count)
        entries = (C.c_uint64 * (count * 3)).from_address(table)
        if not self.launch_status:
            self.pending = tuple((dest, payload + offset, size)
                                 for offset, dest, size in zip(entries[::3], entries[1::3], entries[2::3]))
        return self.launch_status

    def call(self, name, *args):
        if self.fail_sync and name in ("aclrtSynchronizeStream", "aclrtSynchronizeDevice"):
            raise RuntimeError("sync failed")
        if name == "aclrtSynchronizeStream":
            for dest, source, size in self.pending:
                self.upload(dest, source, size)
            self.pending = ()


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

    def test_disk_hrrn_selects_waiters_only_after_current_request_finishes(self):
        started, release = Event(), Event()
        reads = []
        original = LocalSource.read

        def hold_first(source, pages):
            reads.append(tuple(pages))
            if pages[0] == 0:
                started.set()
                if not release.wait(3):
                    raise TimeoutError("first transfer was not released")
            return original(source, pages)

        with patch.object(LocalSource, "read", hold_first), self.scheduler(policy="disk-hrrn") as scheduler:
            active = scheduler.submit(range(4), self.destination)
            try:
                self.assertTrue(started.wait(3))
                # At the subsequent admission the single-page request has the higher wait/size ratio.
                with patch("superload.runtime.perf_counter_ns", return_value=10):
                    large = scheduler.submit(range(4, 12), self.destination + 4 * self.page_bytes)
                    small = scheduler.submit([12], self.destination + 12 * self.page_bytes)
            finally:
                release.set()
            for future in (active, large, small):
                future.result(timeout=3)
        self.assertEqual(reads[:3], [(0, 1), (2, 3), (12,)])
        self.assertEqual(self.device.download(self.destination, 13 * self.page_bytes), self.expected(range(13)))

    def scheduler(self, **options):
        return ReloadScheduler(self.file, geometry=self.geometry, device=self.device, chunk_pages=2, **options)

    def test_read_chunk_policy_checks_each_size_and_clipped_tail(self):
        policy = ReadChunkPolicy((2, 4, 8), (1, 2, 3, 5, 6, 7, 8, 9), 100, 3, 0.1, 0.01)
        self.assertEqual(policy.select(8, False, 0), (8, "largest"))
        self.assertEqual(policy.select(8, False, 2), (4, "risk-shrink"))
        self.assertEqual(policy.select(8, True, 0), (2, "contention"))
        self.assertEqual(policy.select(3, False, 20), (3, "largest"))
        strict = ReadChunkPolicy((2, 4), (1, 2, 3, 5), 100, 0, 0.01, 0.01)
        self.assertEqual(strict.select(4, False, 1), (2, "risk-fallback"))

    def test_batch_arrivals_share_timestamp_and_apply_read_priority(self):
        reads = []
        read = LocalSource.read

        def record(source, pages):
            reads.append(tuple(pages))
            return read(source, pages)

        options = ReadChunkPolicy((2, 4), (1, 2, 3, 4), 10**9, 4, 0.01, 0.01)
        with (patch.object(LocalSource, "read", record),
              ReloadScheduler(self.file, geometry=self.geometry, device=self.device, chunk_pages=4,
                              short_pages=1, priority_burst=1, read_chunk_policy=options) as scheduler):
            futures = scheduler.submit_batch([
                (range(8), self.destination),
                ([8], self.destination + 8 * self.page_bytes),
                ([9], self.destination + 9 * self.page_bytes),
            ])
            results = [future.result(timeout=3) for future in futures]
        self.assertEqual(len({result.submitted_ns for result in results}), 1)
        self.assertEqual(reads[:3], [(8,), (0, 1), (9,)])
        self.assertEqual(self.device.download(self.destination, 10 * self.page_bytes), self.expected(range(10)))

    def test_batch_validation_does_not_admit_any_request(self):
        with self.scheduler() as scheduler:
            with self.assertRaisesRegex(ValueError, "destination overlaps"):
                scheduler.submit_batch([([0, 1], self.destination), ([2], self.destination + self.page_bytes)])
            result = scheduler.submit([3, 4], self.destination).result(timeout=3)
        self.assertEqual(result.request_id, 0)
        self.assertEqual(self.device.download(self.destination, 2 * self.page_bytes), self.expected([3, 4]))

    def test_shared_read_prioritizes_short_consumer_and_pins_source(self):
        started, release = Event(), Event()
        reads, uploads = [], []
        read = LocalSource.read
        upload = self.device.upload

        def hold_read(source, pages):
            reads.append(tuple(pages))
            if pages == (4, 5):
                started.set()
                if not release.wait(3):
                    raise TimeoutError("first read was not released")
            return read(source, pages)

        def record_upload(destination, source, size):
            uploads.append(destination)
            upload(destination, source, size)

        short_dest = self.destination + 16 * self.page_bytes
        with (patch.object(LocalSource, "read", hold_read),
              patch.object(self.device, "upload", record_upload),
              self.scheduler(share_reads=True, short_pages=1, buffer_count=1) as scheduler):
            long = scheduler.submit([4, 5, 6], self.destination)
            try:
                self.assertTrue(started.wait(3))
                short = scheduler.submit([5], short_dest)
            finally:
                release.set()
            self.assertEqual(short.result(3).shared_read_pages, 1)
            self.assertEqual(short.result(3).storage_bytes, 0)
            self.assertEqual(long.result(3).storage_bytes, 3 * self.page_bytes)

        self.assertEqual(reads, [(4, 5), (6,)])
        self.assertEqual(uploads[0], short_dest)
        self.assertEqual(self.device.download(short_dest, self.page_bytes), self.expected([5]))
        self.assertEqual(self.device.download(self.destination, 3 * self.page_bytes), self.expected([4, 5, 6]))

    def test_risk_history_counts_only_short_arrivals_that_still_need_a_read(self):
        policy = ReadChunkPolicy((1, 2), (1, 2), 60_000_000_000, 1, 0.0, 0.0)
        original = LocalSource.read
        for short_pages, expected_reads in (
            ((1,), [(0, 1), (2, 3), (4, 5)]),
            ((1, 12), [(0, 1), (12,), (2,), (3,), (4,), (5,)]),
        ):
            with self.subTest(short_pages=short_pages):
                started, release = Event(), Event()
                reads = []

                def hold_first(source, pages):
                    reads.append(tuple(pages))
                    if pages == (0, 1):
                        started.set()
                        if not release.wait(3):
                            raise TimeoutError("first read was not released")
                    return original(source, pages)

                short_dest = self.destination + 16 * self.page_bytes
                with (patch.object(LocalSource, "read", hold_first),
                      self.scheduler(share_reads=True, short_pages=2, read_chunk_policy=policy) as scheduler):
                    long = scheduler.submit(range(6), self.destination)
                    try:
                        self.assertTrue(started.wait(3))
                        short = scheduler.submit(short_pages, short_dest)
                    finally:
                        release.set()
                    result = short.result(3)
                    self.assertEqual(result.shared_read_pages, 1)
                    self.assertEqual(result.storage_bytes, (len(short_pages) - 1) * self.page_bytes)
                    self.assertEqual(long.result(3).storage_bytes, 6 * self.page_bytes)
                self.assertEqual(reads, expected_reads)
                self.assertEqual(self.device.download(short_dest, len(short_pages) * self.page_bytes),
                                 self.expected(short_pages))

    def test_risk_policy_sees_read_limit_at_a_shared_page(self):
        policy = ReadChunkPolicy((1, 2), (1, 2), 60_000_000_000, 1, 0.0, 0.0)
        next_read, release = Event(), Event()
        read, upload = LocalSource.read, self.device.upload

        def hold_copy(destination, source, size):
            if destination == self.destination and not release.wait(3):
                raise TimeoutError("first copy was not released")
            return upload(destination, source, size)

        def record(source, pages):
            if pages == (2,):
                next_read.set()
            return read(source, pages)

        pages = (0, 1, 2, 0, 3, 4)
        with (patch.object(self.device, "upload", hold_copy),
              patch.object(LocalSource, "read", record),
              patch.object(ReadChunkPolicy, "select", autospec=True, side_effect=ReadChunkPolicy.select) as select,
              self.scheduler(share_reads=True, short_pages=2, read_chunk_policy=policy) as scheduler):
            future = scheduler.submit(pages, self.destination)
            try:
                self.assertTrue(next_read.wait(3))
                self.assertEqual(select.call_args_list[1].args[1:], (1, False, 0))
            finally:
                release.set()
            self.assertEqual(future.result(3).shared_read_pages, 1)
        self.assertEqual(self.device.download(self.destination, len(pages) * self.page_bytes),
                         self.expected(pages))

    def test_shared_read_failure_releases_both_references(self):
        started, release = Event(), Event()

        def fail(source, pages):
            started.set()
            if not release.wait(3):
                raise TimeoutError("first read was not released")
            raise EOFError("shared read failed")

        other = self.destination + self.page_bytes
        with self.scheduler(share_reads=True, buffer_count=1) as scheduler:
            with patch.object(LocalSource, "read", fail):
                first = scheduler.submit([4], self.destination)
                try:
                    self.assertTrue(started.wait(3))
                    second = scheduler.submit([4], other)
                finally:
                    release.set()
                for future in (first, second):
                    with self.assertRaisesRegex(EOFError, "shared read failed"):
                        future.result(3)
            self.assertEqual(scheduler.submit([4], other).result(3).storage_bytes, self.page_bytes)
        self.assertEqual(self.device.download(other, self.page_bytes), self.expected([4]))

    def test_shared_scatter_writes_both_destinations_and_counts_source_once(self):
        started, release = Event(), Event()
        read = LocalSource.read
        upload = self.device.upload
        page_bytes = self.page_bytes
        scatter = Mock()
        scatter.__enter__ = Mock(return_value=scatter)
        scatter.__exit__ = Mock(return_value=False)
        scatter.can_share = True
        scatter.upload.return_value = False

        def hold_read(source, pages):
            started.set()
            if not release.wait(3):
                raise TimeoutError("first read was not released")
            return read(source, pages)

        def pair(source, first, second, *, mapped_source):
            for pages in (first, second):
                offset = 0
                for spans in pages:
                    for dst, size in spans:
                        upload(dst, source + offset, size)
                        offset += size
            return True

        scatter.upload_shared.side_effect = pair
        other = self.destination + 2 * page_bytes
        for second_pages in ([5], [4, 5]):
            with self.subTest(second_pages=second_pages):
                started.clear()
                release.clear()
                scatter.reset_mock()
                with (patch.object(LocalSource, "read", hold_read),
                      patch("superload.runtime.DeviceScatter", return_value=scatter),
                      self.scheduler(share_reads=True, share_h2d=True, device_scatter_library="mock",
                                     buffer_count=1, short_pages=1) as scheduler):
                    first = scheduler.submit_scattered(
                        [4, 5], [[(self.destination + i * page_bytes, page_bytes)] for i in range(2)])
                    try:
                        self.assertTrue(started.wait(3))
                        second = scheduler.submit_scattered(
                            second_pages, [[(other + i * page_bytes, page_bytes)] for i in range(len(second_pages))])
                    finally:
                        release.set()
                    a, b = first.result(3), second.result(3)

                scatter.upload_shared.assert_called_once()
                self.assertEqual(a.shared_upload_bytes + b.shared_upload_bytes, len(second_pages) * page_bytes)
                self.assertEqual(a.storage_bytes + b.storage_bytes, 2 * page_bytes)
                expected = self.expected([4, 5, *second_pages])
                self.assertEqual(self.device.download(self.destination, len(expected)), expected)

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

    def test_native_stripe_readers_share_a_byte_budget_and_static_cache(self):
        blocked, release = Event(), Event()
        read = LocalSource.read_mixed
        page = self.page_bytes

        def hold(source, pages, *args):
            if pages[0] == 0:
                blocked.set()
                if not release.wait(3):
                    raise TimeoutError("test did not release SSD")
            return read(source, pages, *args)

        with patch.object(LocalSource, "read_mixed", hold), self.scheduler(
                read_workers=256, buffer_count=1, buffer_pages=4, byte_staging=True, cached_pages=(2,)) as scheduler:
            head = scheduler.submit_scattered((0, 1), [[(self.destination + j * page, page)] for j in (0, 1)])
            try:
                self.assertTrue(blocked.wait(3))
                tail = scheduler.submit_scattered((2, 3), [[(self.destination + j * page, page)] for j in (2, 3)])
                result = tail.result(3)
                self.assertEqual((result.cached_pages, result.storage_bytes), (1, page))
                self.assertEqual(result.staging_peak_bytes, 4 * page)
                self.assertFalse(head.done())
            finally:
                release.set()
            head.result(3)
        self.assertEqual(self.device.download(self.destination, 4 * page), self.expected(range(4)))

    def test_native_stripe_read_through_cache_reuses_a_recent_ssd_fill(self):
        page = self.page_bytes
        target = (((self.destination, page),),)
        with self.scheduler(read_workers=256, buffer_count=1, buffer_pages=4, byte_staging=True,
                            cached_pages=(0,), host_cache_pages=1) as scheduler:
            for source, hits in ((0, 1), (1, 0), (1, 1), (0, 0)):
                result = scheduler.submit_scattered((source,), target).result(3)
                self.assertEqual(result.cached_pages, hits)
                self.assertEqual(result.storage_bytes, (1 - hits) * page)
                self.assertEqual(self.device.download(self.destination, page), self.expected((source,)))

    def test_shared_host_pool_reuses_seed_and_ssd_slots_without_allocating_on_hits(self):
        page = self.page_bytes
        with self.scheduler(buffer_count=1, buffer_pages=2, byte_staging=True,
                            host_pool_pages=4, cached_pages=(0,)) as scheduler:
            for pages, hits in (((0,), 1), ((1, 2), 0), ((3,), 0), ((0, 1, 2, 3), 4),
                                ((4, 5), 0), ((3, 4, 5), 3)):
                targets = tuple(((self.destination + i * page, page),) for i in range(len(pages)))
                result = scheduler.submit_scattered(pages, targets).result(3)
                self.assertEqual(result.cached_pages, hits)
                self.assertEqual(result.storage_bytes, (len(pages) - hits) * page)
                self.assertEqual(result.staging_payload_bytes, result.storage_bytes)
                self.assertEqual(result.shared_read_pages, 0)
                self.assertEqual(self.device.download(self.destination, len(pages) * page), self.expected(pages))

    def test_shared_host_pool_evicts_only_the_needed_prefix_of_a_read(self):
        page = self.page_bytes

        def targets(pages):
            return tuple(((self.destination + index * page, page),) for index in range(len(pages)))

        with ReloadScheduler(self.file, geometry=self.geometry, device=self.device, chunk_pages=4,
                             buffer_count=1, buffer_pages=4, byte_staging=True, host_pool_pages=4,
                             short_pages=2) as scheduler:
            initial = (1, 2, 3, 4)
            scheduler.submit_scattered(initial, targets(initial)).result(3)
            new = scheduler.submit_scattered((5,), targets((5,))).result(3)
            self.assertEqual(new.storage_bytes, page)

            retained = (2, 3, 4, 5)
            result = scheduler.submit_scattered(retained, targets(retained)).result(3)
            self.assertEqual((result.cached_pages, result.storage_bytes), (4, 0))
            self.assertEqual(self.device.download(self.destination, 4 * page), self.expected(retained))

    def test_shared_host_pool_discards_failed_reads(self):
        page = self.page_bytes
        with self.scheduler(buffer_count=1, buffer_pages=2, byte_staging=True,
                            host_pool_pages=2) as scheduler:
            targets = (((self.destination, page),),)
            with patch.object(LocalSource, "read_mixed", side_effect=OSError("read failed")):
                with self.assertRaisesRegex(OSError, "read failed"):
                    scheduler.submit_scattered((1,), targets).result(3)
            result = scheduler.submit_scattered((1,), targets).result(3)
            self.assertEqual((result.cached_pages, result.storage_bytes), (0, page))
            result = scheduler.submit_scattered((1,), targets).result(3)
            self.assertEqual((result.cached_pages, result.storage_bytes), (1, 0))

    def test_parallel_long_reads_keep_staging_for_a_late_short_request(self):
        started, released = Event(), Event()
        read = LocalSource.read_mixed
        page = self.page_bytes
        policy = ReadChunkPolicy((1, 2), (1, 2), 1_000_000, 2, 0.01, 0.01, read_workers=256)

        def hold(source, pages, *args):
            if pages[0] < 6:
                started.set()
                if not released.wait(3):
                    raise TimeoutError("test did not release SSD")
            return read(source, pages, *args)

        with patch.object(LocalSource, "read_mixed", hold), self.scheduler(
                read_workers=256, buffer_count=1, buffer_pages=4, byte_staging=True, short_pages=2,
                read_chunk_policy=policy) as scheduler:
            long = scheduler.submit_scattered(range(6), [[(self.destination + j * page, page)] for j in range(6)])
            try:
                self.assertTrue(started.wait(3))
                short = scheduler.submit_scattered((6, 7), [[(self.destination + j * page, page)] for j in (6, 7)])
                self.assertEqual(short.result(3).pages, 2)
                self.assertFalse(long.done())
            finally:
                released.set()
            self.assertEqual(long.result(3).pages, 6)

    def test_shared_pool_reserves_read_budget_for_a_late_short_request(self):
        started, released = Event(), Event()
        read = LocalSource.read_mixed
        page = self.page_bytes

        def hold(source, pages, *args):
            if pages[0] < 4:
                started.set()
                if not released.wait(4):
                    raise TimeoutError("test did not release long reads")
            return read(source, pages, *args)

        def targets(pages):
            return [[(self.destination + position * page, page)] for position in pages]

        with patch.object(LocalSource, "read_mixed", hold), self.scheduler(
                read_workers=4, buffer_count=1, buffer_pages=4, byte_staging=True, host_pool_pages=6,
                short_pages=2, short_chunk_pages=2) as scheduler:
            long = scheduler.submit_scattered(range(4), targets(range(4)))
            try:
                self.assertTrue(started.wait(3))
                short = scheduler.submit_scattered((6, 7), targets((6, 7)))
                self.assertEqual(short.result(2).pages, 2)
                self.assertFalse(long.done())
            finally:
                released.set()
            self.assertEqual(long.result(3).pages, 4)

    def test_mixed_reload_packs_actual_bytes_and_keeps_other_bytes(self):
        stripe = 512
        sidecar = self.file.with_name("stripe.bin")
        sidecar.write_bytes(b"".join(bytes([100 + i]) * stripe for i in range(32)))
        page = self.page_bytes
        tail = self.destination + 2 * page
        original = C.create_string_buffer(b"z" * page)
        self.device.upload(tail, C.addressof(original), page)
        with self.scheduler(stripe_path=sidecar, stripe_bytes=stripe, cached_pages=(0,),
                            byte_staging=True) as scheduler:
            result = scheduler.submit_mixed((0, 2, 1),
                                            (((self.destination, page),),
                                             ((tail, stripe // 2), (tail + stripe, stripe // 2)),
                                             ((self.destination + page, page),)),
                                            logical_pages=3).result(timeout=3)
        self.assertEqual(result.cached_pages, 1)
        self.assertEqual(result.storage_bytes, page + stripe)
        self.assertEqual(result.bytes_copied, 2 * page + stripe)
        self.assertEqual(result.staging_payload_bytes, 2 * page + stripe)
        self.assertGreaterEqual(result.staging_peak_bytes, page + stripe)
        self.assertEqual(self.device.download(self.destination, 2 * page), self.expected((0, 1)))
        self.assertEqual(self.device.download(tail, page),
                         bytes([102]) * (stripe // 2) + b"z" * (stripe // 2)
                         + bytes([102]) * (stripe // 2) + b"z" * (page - stripe * 3 // 2))

    def test_one_parity_slot_recovers_either_endpoint_from_existing_staging(self):
        for first, second in ((4, 11), (11, 4)):
            with self.subTest(first=first), self.scheduler(parity_pairs=[(4, 11)], anchor_ttl_ms=10_000) as scheduler:
                original = scheduler.submit([first], self.destination).result(timeout=3)
                recovered = scheduler.submit_scattered([second], [[
                    (self.destination + self.page_bytes, self.page_bytes),
                ]]).result(timeout=3)
                self.assertEqual(original.storage_bytes, self.page_bytes)
                self.assertEqual((recovered.storage_bytes, recovered.recovered_pages), (0, 1))
                self.assertEqual(self.device.download(self.destination, 2 * self.page_bytes),
                                 self.expected((first, second)))

    def test_unavailable_expired_and_overwritten_anchors_fall_back_to_file(self):
        for ttl, buffers in ((0, 2), (10_000, 1)):
            with self.subTest(ttl=ttl, buffers=buffers), self.scheduler(
                    parity_pairs=[(4, 11)], anchor_ttl_ms=ttl, buffer_count=buffers) as scheduler:
                for page in (4, 11):
                    result = scheduler.submit([page], self.destination).result(timeout=3)
                    self.assertEqual((result.storage_bytes, result.recovered_pages), (self.page_bytes, 0))
                    self.assertEqual(self.device.download(self.destination, self.page_bytes), self.expected((page,)))

    def test_anchor_expires_without_reusing_its_staging_slot(self):
        now = 0
        with patch("superload.schemes.page_cache.perf_counter_ns", side_effect=lambda: now), self.scheduler(
                parity_pairs=[(4, 11)], anchor_ttl_ms=2) as scheduler:
            scheduler.submit([4], self.destination).result(timeout=3)
            now = 2_000_000
            result = scheduler.submit([11], self.destination + self.page_bytes).result(timeout=3)
        self.assertEqual((result.storage_bytes, result.recovered_pages), (self.page_bytes, 0))
        self.assertEqual(self.device.download(self.destination, 2 * self.page_bytes), self.expected((4, 11)))

    def test_parity_reuses_spare_staging_without_losing_anchor_to_unrelated_reads(self):
        for reuse in (False, True):
            for first, second in ((4, 11), (11, 4)):
                pages = (first, 8, 9, second)
                with self.subTest(reuse=reuse, first=first), self.scheduler(
                        buffer_count=1, buffer_pages=6, parity_pairs=[(4, 11)],
                        anchor_ttl_ms=10_000, parity_reuse_staging=reuse) as scheduler:
                    for i, page in enumerate(pages):
                        result = scheduler.submit([page], self.destination + i * self.page_bytes).result(timeout=3)
                    self.assertEqual(result.recovered_pages, int(reuse))
                    self.assertEqual(result.storage_bytes, 0 if reuse else self.page_bytes)
                self.assertEqual(self.device.download(self.destination, 4 * self.page_bytes), self.expected(pages))

    def test_expired_parity_anchor_is_kept_only_for_a_peer_queued_before_expiry(self):
        for keep, late in ((False, False), (True, False), (True, True)):
            started, release = Event(), Event()
            clock_offset = 0
            clock = lambda: perf_counter_ns() + clock_offset
            read = LocalSource.read

            def hold(source, pages):
                if pages == (8, 9):
                    started.set()
                    if not release.wait(3):
                        raise TimeoutError("test did not release storage")
                return read(source, pages)

            with (self.subTest(keep=keep, late=late),
                  patch("superload.schemes.page_cache.perf_counter_ns", side_effect=clock),
                  patch("superload.runtime.perf_counter_ns", side_effect=clock),
                  patch.object(LocalSource, "read", hold),
                  self.scheduler(buffer_count=1, buffer_pages=6, parity_pairs=[(4, 11)], anchor_ttl_ms=2000,
                                 parity_reuse_staging=True, parity_keep_for_pending=keep) as scheduler):
                scheduler.submit([4], self.destination).result(timeout=3)
                active = scheduler.submit([8, 9], self.destination + self.page_bytes)
                try:
                    self.assertTrue(started.wait(3))
                    if late:
                        clock_offset = 3_000_000_000
                    peer = scheduler.submit([11], self.destination + 3 * self.page_bytes)
                    if not late:
                        clock_offset = 3_000_000_000
                finally:
                    release.set()
                active.result(timeout=3)
                self.assertEqual(peer.result(timeout=3).recovered_pages, int(keep and not late))
                self.assertEqual(self.device.download(self.destination, 4 * self.page_bytes),
                                 self.expected((4, 8, 9, 11)))

    def test_parity_staging_ranges_keep_the_original_inflight_buffer_limit(self):
        first_write, release, second_read = Event(), Event(), Event()
        read = PageCache.read
        write = self.device.upload

        def record(cache, source, pages, anchors):
            if tuple(pages) == (11,):
                second_read.set()
            return read(cache, source, pages, anchors)

        def gate(destination, source, size):
            if destination == self.destination:
                first_write.set()
                if not release.wait(3):
                    raise TimeoutError("test did not release the write")
            write(destination, source, size)

        with (patch.object(PageCache, "read", record), patch.object(self.device, "upload", gate),
              self.scheduler(buffer_count=1, buffer_pages=6, parity_pairs=[(4, 11)],
                             parity_reuse_staging=True, anchor_ttl_ms=10_000) as scheduler):
            first = scheduler.submit([4], self.destination)
            try:
                self.assertTrue(first_write.wait(3))
                second = scheduler.submit([11], self.destination + self.page_bytes)
                self.assertFalse(second_read.wait(0.05))
            finally:
                release.set()
            first.result(timeout=3)
            self.assertEqual(second.result(timeout=3).recovered_pages, 1)
        self.assertTrue(second_read.is_set())
        self.assertEqual(self.device.download(self.destination, 2 * self.page_bytes), self.expected((4, 11)))

    @unittest.skipUnless(find_spec("numpy"), "optional NumPy XOR backend")
    def test_numpy_parity_matches_raw_in_both_directions(self):
        for pages in ((4, 11), (11, 4)):
            with self.subTest(pages=pages), self.scheduler(parity_pairs=[pages], parity_xor="numpy") as scheduler:
                result = scheduler.submit(pages, self.destination).result(timeout=3)
                self.assertEqual((result.storage_bytes, result.recovered_pages), (self.page_bytes, 1))
                self.assertEqual(self.device.download(self.destination, 2 * self.page_bytes), self.expected(pages))

    def test_decode_mixed_extents_preserves_original_offsets_and_partial_byte_counts(self):
        with self.scheduler(parity_pairs=[(4, 11)], cached_pages=[9], anchor_ttl_ms=0) as scheduler:
            result = scheduler.submit([4, 11, 9, 13], self.destination).result(timeout=3)
        self.assertEqual((result.storage_bytes, result.cached_pages, result.recovered_pages),
                         (2 * self.page_bytes, 1, 1))
        self.assertEqual(self.device.download(self.destination, 4 * self.page_bytes),
                         self.expected((4, 11, 9, 13)))

    def test_parity_source_from_concurrent_request_is_only_published_after_read(self):
        started, release = Event(), Event()
        native_read = LocalSource.read

        def gate(source, pages):
            if tuple(pages) == (4,):
                started.set()
                if not release.wait(3):
                    raise TimeoutError("first read was not released")
            return native_read(source, pages)

        with patch.object(LocalSource, "read", gate), self.scheduler(
                parity_pairs=[(4, 11)], anchor_ttl_ms=10_000) as scheduler:
            first = scheduler.submit([4], self.destination)
            try:
                self.assertTrue(started.wait(3))
                second = scheduler.submit([11], self.destination + self.page_bytes)
                self.assertFalse(second.done())
            finally:
                release.set()
            self.assertEqual(first.result(timeout=3).storage_bytes, self.page_bytes)
            self.assertEqual(second.result(timeout=3).storage_bytes, 0)
        self.assertEqual(self.device.download(self.destination, 2 * self.page_bytes), self.expected((4, 11)))

    def test_pinned_bounce_reuses_one_whole_page_and_preserves_scatter_order(self):
        allocated = []

        def host_slot(stack, device, size, *, pinned):
            self.assertTrue(pinned)
            self.assertEqual(size, self.page_bytes)
            slot = HostBuffer(size)
            stack.callback(slot.close)
            allocated.append(slot.address)
            return slot

        half = self.page_bytes // 2
        self.file.write_bytes(b"".join(bytes([part]) * half for part in range(64)))
        addresses = [self.destination + half * offset for offset in (7, 0, 3, 2)]
        destinations = [[(address, half) for address in addresses[:2]],
                        [(address, half) for address in addresses[2:]]]
        with (patch("superload.runtime.stage_buffer", side_effect=host_slot),
              patch.object(self.device, "upload", wraps=self.device.upload) as upload,
              self.scheduler(pinned_bounce_pages=1) as scheduler):
            scheduler.submit_scattered([4, 2], destinations).result(timeout=3)
        self.assertEqual([call.args[1] for call in upload.call_args_list],
                         [allocated[0], allocated[0] + half] * 2)
        self.assertEqual([self.device.download(addr, half) for addr in addresses],
                         [bytes([part]) * half for part in (8, 9, 4, 5)])

    def test_device_scatter_waits_for_writes_and_falls_back_on_unaligned_spans(self):
        self.device = ScatterCPU()
        half = self.page_bytes // 2
        self.file.write_bytes(b"".join(bytes([part]) * half for part in range(64)))
        addresses = [self.destination + half * offset for offset in (7, 0, 3, 2)]
        destinations = [[(address, half) for address in addresses[:2]],
                        [(address, half) for address in addresses[2:]]]
        fallback = self.destination + 9 * half + 1
        symbols = SimpleNamespace(aclrtlaunch_superload_scatter=Mock(side_effect=self.device.launch))
        with patch("superload.hardware.scatter.C.CDLL", return_value=symbols), self.scheduler(
                device_scatter_library="scatter.so", device_scatter_pages=1) as scheduler:
            scheduler.submit_scattered([4, 2], destinations).result(timeout=3)
            scheduler.submit_scattered([3], [[(fallback, self.page_bytes)]]).result(timeout=3)
        self.assertEqual(self.device.launches, [2, 2])
        self.assertEqual([self.device.download(addr, half) for addr in addresses],
                         [bytes([part]) * half for part in (8, 9, 4, 5)])
        self.assertEqual(self.device.download(fallback, self.page_bytes), bytes([6]) * half + bytes([7]) * half)

    def test_device_scatter_reads_each_group_from_mapped_host_memory(self):
        device = ScatterCPU()
        half = self.page_bytes // 2
        pages = [[(self.destination + i * half, half), (self.destination + (i + 2) * half, half)]
                 for i in range(2)]
        symbols = SimpleNamespace(aclrtlaunch_superload_scatter=Mock(side_effect=device.launch))
        payload = C.create_string_buffer(b"".join(bytes([i]) * half for i in range(4)))
        with (patch("superload.hardware.scatter.C.CDLL", return_value=symbols),
              DeviceScatter(device, "scatter.so", self.page_bytes, 1) as scatter):
            self.assertTrue(scatter.upload(0, pages, mapped_source=C.addressof(payload)))
        self.assertEqual(device.launches, [2, 2])
        self.assertEqual(device.download(self.destination, 4 * half),
                         b"".join(bytes([i]) * half for i in (0, 2, 1, 3)))

    def test_byte_staging_scatter_reads_from_mapped_slot_offset(self):
        self.device = ScatterCPU()
        self.device.lib.aclrtGetCurrentContext = SimpleNamespace()
        self.device.lib.aclrtSetCurrentContext = SimpleNamespace()
        read_started, release = Event(), Event()
        read_mixed = LocalSource.read_mixed
        mapping = []
        half = self.page_bytes // 2
        symbols = SimpleNamespace(aclrtlaunch_superload_scatter=Mock(side_effect=self.device.launch),
                                  aclrtlaunch_superload_scatter_pair=Mock())

        @contextmanager
        def register_host(address, size, *, mapped):
            self.assertTrue(mapped)
            mapping.append(address)
            yield address

        def hold_first_read(source, pages, *args):
            if pages == (4,):
                read_started.set()
                if not release.wait(3):
                    raise TimeoutError("first byte-staging read was not released")
            return read_mixed(source, pages, *args)

        left = [[(self.destination, half), (self.destination + half, half)]]
        right = [[(self.destination + self.page_bytes, half), (self.destination + 3 * half, half)]]
        with (patch("superload.runtime.Ascend", ScatterCPU),
              patch("superload.hardware.scatter.C.CDLL", return_value=symbols),
              patch.object(self.device, "register_host", register_host, create=True),
              patch.object(LocalSource, "read_mixed", hold_first_read),
              self.scheduler(share_reads=True, share_h2d=True, device_scatter_library="scatter.so",
                             byte_staging=True, buffer_count=1, buffer_pages=2, read_workers=2,
                             short_chunk_pages=1) as scheduler):
            first = scheduler.submit_scattered([4], left)
            try:
                self.assertTrue(read_started.wait(3))
                scheduler.submit_scattered([5], right).result(3)
                launch = symbols.aclrtlaunch_superload_scatter
                launch.assert_called_once()
                self.assertEqual(launch.call_args.args[2], mapping[0] + self.page_bytes)
            finally:
                release.set()
            first.result(3)
        self.assertEqual(self.device.download(self.destination, 2 * self.page_bytes), self.expected([4, 5]))

    def test_device_scatter_failure_releases_request_and_avoids_reusing_scratch(self):
        self.device = ScatterCPU()
        self.device.launch_status = 123
        half = self.page_bytes // 2
        slots = [[(self.destination, half), (self.destination + 3 * half, half)]]
        symbols = SimpleNamespace(aclrtlaunch_superload_scatter=Mock(side_effect=self.device.launch))
        with patch("superload.hardware.scatter.C.CDLL", return_value=symbols), self.scheduler(
                device_scatter_library="scatter.so") as scheduler:
            with self.assertRaisesRegex(RuntimeError, "scatter launch returned 123"):
                scheduler.submit_scattered([4], slots).result(timeout=3)
            scheduler.submit_scattered([5], slots).result(timeout=3)
        self.assertEqual(self.device.launches, [2])
        self.assertEqual(self.device.download(self.destination, half), bytes([6]) * half)
        self.assertEqual(self.device.download(self.destination + 3 * half, half), bytes([6]) * half)

    def test_device_scatter_queues_both_uploads_before_the_kernel_and_waits_once(self):
        self.device = ScatterCPU()
        half = self.page_bytes // 2
        slots = [[(self.destination + 2 * half, half), (self.destination, half)]]
        call = self.device.call
        queued, operations, scatter_reads, arena = [], [], [], []

        @contextmanager
        def register_host(address, size):
            arena.append(address)
            yield

        @contextmanager
        def allocate_host(size):
            with self.device.allocate(size) as address:
                yield SimpleNamespace(address=address)

        def stream_call(name, *args):
            if name == "aclrtMemcpyAsync":
                dest, _, source, size, _, _ = args
                operations.append("copy")
                scatter_reads.append(source)
                queued.append(partial(self.device.upload, dest, source, size))
                return
            if name == "aclrtSynchronizeStream":
                operations.append("wait")
                while queued:
                    queued.pop(0)()
            return call(name, *args)

        def launch(*args):
            operations.append("scatter")
            queued.append(partial(self.device.launch, *args))
            return 0

        symbols = SimpleNamespace(aclrtlaunch_superload_scatter=Mock(side_effect=launch))
        for registered in (False, True):
            with self.subTest(registered=registered):
                operations.clear()
                scatter_reads.clear()
                arena.clear()
                with (patch("superload.hardware.scatter.C.CDLL", return_value=symbols),
                      patch.object(self.device, "allocate_host", allocate_host, create=True),
                      patch.object(self.device, "register_host", register_host, create=True),
                      patch.object(self.device, "call", side_effect=stream_call),
                      self.scheduler(device_scatter_library="scatter.so", device_scatter_async=True,
                                     register_staging=registered) as scheduler):
                    scheduler.submit_scattered([4], slots).result(timeout=3)
                if registered:
                    self.assertEqual(scatter_reads[0], arena[0])
                self.assertEqual(operations, ["copy", "copy", "scatter", "wait"])
                for address, size in slots[0]:
                    self.assertEqual(self.device.download(address, size), bytes([5]) * size)

    def test_device_scatter_rejects_new_writes_when_completion_cannot_be_verified(self):
        self.device = ScatterCPU()
        self.device.fail_sync = True
        half = self.page_bytes // 2
        slots = [[(self.destination, half), (self.destination + 3 * half, half)]]
        symbols = SimpleNamespace(aclrtlaunch_superload_scatter=Mock(side_effect=self.device.launch))
        with patch("superload.hardware.scatter.C.CDLL", return_value=symbols), self.scheduler(
                device_scatter_library="scatter.so") as scheduler:
            with self.assertRaisesRegex(RuntimeError, "could not drain pending writes"):
                scheduler.submit_scattered([4], slots).result(timeout=3)
            with self.assertRaisesRegex(RuntimeError, "could not drain pending writes"):
                scheduler.submit([5], self.destination).result(timeout=3)
        self.assertEqual(self.device.launches, [2])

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

    def test_chunk_round_robin_rotates_among_waiting_requests(self):
        started, release = Event(), Event()
        reads = []
        read = LocalSource.read

        def gate(source, pages):
            reads.append(tuple(pages))
            if pages[0] == 0:
                started.set()
                if not release.wait(3):
                    raise TimeoutError("test did not release the first read")
            return read(source, pages)

        with patch.object(LocalSource, "read", gate), self.scheduler(policy="chunk-rr") as scheduler:
            first = scheduler.submit(range(6), self.destination)
            try:
                self.assertTrue(started.wait(3))
                second = scheduler.submit(range(6, 10), self.destination + 6 * self.page_bytes)
                third = scheduler.submit(range(10, 14), self.destination + 10 * self.page_bytes)
            finally:
                release.set()
            for future in (first, second, third):
                future.result(timeout=3)
        self.assertEqual(reads, [(0, 1), (6, 7), (10, 11), (2, 3), (8, 9), (12, 13), (4, 5)])
        self.assertEqual(self.device.download(self.destination, 14 * self.page_bytes), self.expected(range(14)))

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

    def test_scatter_coalesces_contiguous_planes_within_the_slot_budget(self):
        half = self.page_bytes // 2
        self.file.write_bytes(b"".join(bytes([part]) * half for part in range(64)))
        # The first plane is contiguous in request order. The second has a gap.
        locations = (0, 5, 1, 7)
        spans = [(self.destination + n * half, half) for n in locations]
        destinations = (spans[:2], spans[2:])
        for buffer_pages, expected_uploads in ((2, 4), (3, 3)):
            with self.subTest(buffer_pages=buffer_pages), patch.object(
                    self.device, "upload", wraps=self.device.upload) as upload:
                with self.scheduler(buffer_pages=buffer_pages, coalesce_scattered=True) as scheduler:
                    scheduler.submit_scattered([4, 2], destinations).result(timeout=3)
                self.assertEqual(upload.call_count, expected_uploads)
                self.assertEqual([self.device.download(address, length) for address, length in spans],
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
            if 0 < pages[0] < 24 and not body_read.is_set() and not release_short.is_set():
                if not copying_short.wait(3):
                    raise TimeoutError("short transfer did not reach the copy stage")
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

    def test_short_chunk_size_is_independent_of_long_body_size(self):
        calls = []
        read = LocalSource.read

        def record(source, pages):
            calls.append(tuple(pages))
            return read(source, pages)

        with patch.object(LocalSource, "read", record), ReloadScheduler(
            self.file, geometry=self.geometry, device=self.device, chunk_pages=4,
            first_chunk_pages=2, short_chunk_pages=2, buffer_pages=4,
        ) as scheduler:
            scheduler.submit(range(3), self.destination).result(timeout=3)
            scheduler.submit(range(3, 11), self.destination + 3 * self.page_bytes).result(timeout=3)

        self.assertEqual(calls, [(0, 1), (2,), (3, 4), (5, 6, 7, 8), (9, 10)])
        self.assertEqual(self.device.download(self.destination, 11 * self.page_bytes), self.expected(range(11)))

    def test_contended_limit_applies_while_low_reload_waits_for_upload(self):
        first_read, release_read = Event(), Event()
        first_copy, release_copy = Event(), Event()
        contended_read = Event()
        read, upload = LocalSource.read, self.device.upload
        reads = []

        def gate_read(source, pages):
            reads.append(tuple(pages))
            if pages[0] == 0:
                first_read.set()
                if not release_read.wait(3):
                    raise TimeoutError("first read was not released")
            if pages[0] == 4:
                contended_read.set()
            return read(source, pages)

        def gate_copy(dest, source, size):
            if dest == self.destination:
                first_copy.set()
                if not release_copy.wait(3):
                    raise TimeoutError("first copy was not released")
            upload(dest, source, size)

        with patch.object(LocalSource, "read", gate_read), patch.object(self.device, "upload", gate_copy):
            with ReloadScheduler(self.file, geometry=self.geometry, device=self.device, chunk_pages=4,
                                 contended_chunk_pages=2, buffer_count=3) as scheduler:
                high = scheduler.submit(range(12), self.destination)
                try:
                    self.assertTrue(first_read.wait(3))
                    low = scheduler.submit([12], self.destination + 12 * self.page_bytes)
                    release_read.set()
                    self.assertTrue(first_copy.wait(3))
                    self.assertTrue(contended_read.wait(3))
                    self.assertFalse(low.done())
                    self.assertEqual(reads[:3], [(0, 1, 2, 3), (12,), (4, 5)])
                finally:
                    release_read.set()
                    release_copy.set()
                for future in (high, low):
                    future.result(timeout=3)
        self.assertEqual(self.device.download(self.destination, 13 * self.page_bytes), self.expected(range(13)))

    def test_progressive_chunks_shrink_on_each_low_arrival_and_reset_when_idle(self):
        read = LocalSource.read
        gates = {page: (Event(), Event()) for page in (0, 8, 12, 14)}
        reads = []

        def record(source, pages):
            reads.append(tuple(pages))
            if pages[0] in gates:
                started, release = gates[pages[0]]
                started.set()
                if not release.wait(3):
                    raise TimeoutError("test did not release the high-reload read")
            return read(source, pages)

        with patch.object(LocalSource, "read", record), ReloadScheduler(
            self.file, geometry=self.geometry, device=self.device, chunk_pages=8,
            min_chunk_pages=2, short_chunk_pages=2,
        ) as scheduler:
            high = scheduler.submit(range(20), self.destination)
            try:
                for high_page, low_page in ((0, 20), (8, 22), (12, 24)):
                    started, release = gates[high_page]
                    self.assertTrue(started.wait(3))
                    low = scheduler.submit(range(low_page, low_page + 2),
                                           self.destination + low_page * self.page_bytes)
                    release.set()
                    low.result(timeout=3)
                self.assertTrue(gates[14][0].wait(3))
            finally:
                for _, release in gates.values():
                    release.set()
            high.result(timeout=3)
            self.assertEqual([len(pages) for pages in reads if pages[0] < 20], [8, 4, 2, 2, 2, 2])
            self.assertEqual([pages for pages in reads if pages[0] >= 20], [(20, 21), (22, 23), (24, 25)])
            self.assertEqual(self.device.download(self.destination, 26 * self.page_bytes), self.expected(range(26)))
            reads.clear()
            scheduler.submit(range(16), self.destination).result(timeout=3)
            self.assertEqual([len(pages) for pages in reads], [8, 8])

    def test_progressive_chunks_recover_after_two_consecutive_quiet_rounds(self):
        read, upload = LocalSource.read, self.device.upload
        gates = {page: (Event(), Event()) for page in (0, 12)}
        copying, release_copy, recovered_read = Event(), Event(), Event()
        high_sizes = []

        def record(source, pages):
            if pages[0] < 28:
                high_sizes.append(len(pages))
            if pages[0] == 20:
                recovered_read.set()
            if pages[0] in gates:
                started, release = gates[pages[0]]
                started.set()
                if not release.wait(3):
                    raise TimeoutError("test did not release the high-reload read")
            return read(source, pages)

        def gate_copy(dest, source, size):
            if dest == self.destination + 18 * self.page_bytes:
                copying.set()
                if not release_copy.wait(3):
                    raise TimeoutError("test did not release the second quiet round's copy")
            upload(dest, source, size)

        with patch.object(LocalSource, "read", record), patch.object(self.device, "upload", gate_copy), ReloadScheduler(
            self.file, geometry=self.geometry, device=self.device, chunk_pages=8,
            min_chunk_pages=2,
        ) as scheduler:
            high = scheduler.submit(range(28), self.destination)
            try:
                for high_page, low_page in ((0, 28), (12, 29)):
                    started, release = gates[high_page]
                    self.assertTrue(started.wait(3))
                    low = scheduler.submit([low_page], self.destination + low_page * self.page_bytes)
                    release.set()
                    low.result(timeout=3)
                self.assertTrue(copying.wait(3))
                self.assertTrue(recovered_read.wait(3))
            finally:
                release_copy.set()
                for _, release in gates.values():
                    release.set()
            high.result(timeout=3)
        self.assertEqual(high_sizes, [8, 4, 4, 2, 2, 8])
        self.assertEqual(self.device.download(self.destination, 30 * self.page_bytes), self.expected(range(30)))

    def test_variable_chunks_must_fit_buffer_capacity(self):
        with self.assertRaisesRegex(ValueError, "fit"):
            self.scheduler(first_chunk_pages=1, tail_chunk_pages=8, buffer_pages=4)
        with self.assertRaises(ValueError):
            self.scheduler(first_chunk_pages=0)
        with self.assertRaisesRegex(ValueError, "min_chunk_pages"):
            self.scheduler(min_chunk_pages=3)
        with self.assertRaisesRegex(ValueError, "without first or tail"):
            self.scheduler(min_chunk_pages=1, first_chunk_pages=2)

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
