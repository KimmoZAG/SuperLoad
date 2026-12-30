"""Long-lived scheduling of independent reloads from a page-first KV file."""

from __future__ import annotations

import ctypes as C
import mmap
import os
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from heapq import merge
from math import expm1, isfinite
from operator import index
from queue import Queue
from threading import Lock, Thread, current_thread
from time import perf_counter_ns
from types import SimpleNamespace

from .dataset.corpus import LAYOUTS
from .hardware.device import Ascend, HostBuffer, stage_buffer
from .hardware.scatter import DeviceScatter
from .integrations.nz_stripes import NZPrefixKey
from .schemes.bidaw import disk_priority
from .schemes.host_cache import HostPageCache
from .schemes.local import LocalSource
from .schemes.page_cache import PageCache


@dataclass(frozen=True)
class ReadChunkPolicy:
    """Per-read risk budget using service times measured at the configured worker limit."""

    candidates: tuple[int, ...]
    upper_ns: tuple[int, ...]
    history_ns: int
    blocking_budget_ns: int
    epsilon: float
    delta: float
    read_workers: int = 1

    @classmethod
    def from_config(cls, config):
        if not isinstance(config, dict):
            raise ValueError("read_chunk_policy must be a JSON object")
        try:
            options = dict(config)
            for key in ("candidates", "upper_ns"):
                options[key] = tuple(map(index, options[key]))
            for key in ("history_ns", "blocking_budget_ns"):
                options[key] = index(options[key])
            options["read_workers"] = index(options.get("read_workers", 1))
            return cls(**options)
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError(f"invalid read_chunk_policy fields: {error}") from error

    def __post_init__(self):
        if (not self.candidates or tuple(sorted(set(self.candidates))) != self.candidates
                or self.candidates[0] < 1 or len(self.upper_ns) < self.candidates[-1]
                or any(bound <= 0 for bound in self.upper_ns)):
            raise ValueError("candidate pages must be increasing and have positive read bounds, including clipped tails")
        if self.read_workers < 1:
            raise ValueError("the calibrated read worker limit must be positive")
        if self.history_ns <= 0 or self.blocking_budget_ns < 0 or not (
            isfinite(self.epsilon) and 0 <= self.delta <= self.epsilon < 1
        ):
            raise ValueError("invalid arrival window or blocking risk budget")

    def to_config(self):
        options = asdict(self)
        if self.read_workers == 1:
            # Historical runners use one worker and do not accept this field.
            options.pop("read_workers")
        return options

    def validate_scheduler(self, policy, read_workers, chunk_pages, chunk_overrides):
        if (policy != "superload" or read_workers != self.read_workers
                or any(value is not None for value in chunk_overrides)
                or self.candidates[-1] != chunk_pages):
            raise ValueError("read_chunk_policy requires the calibrated SuperLoad read worker limit, "
                             "no other high-load chunk rules, "
                             "and a matching chunk_pages cap")

    def select(self, remaining, low_waiting, low_arrivals):
        smallest = min(remaining, self.candidates[0])
        if low_waiting:
            return smallest, "contention"
        for candidate in reversed(self.candidates):
            pages = min(remaining, candidate)
            risk_window = max(self.upper_ns[pages - 1] - self.blocking_budget_ns, 0)
            risk = self.delta - expm1(-low_arrivals * risk_window / self.history_ns)
            if risk <= self.epsilon:
                return pages, "risk-shrink" if pages < min(remaining, self.candidates[-1]) else "largest"
        return smallest, "risk-fallback"


@dataclass(frozen=True)
class ReloadResult:
    request_id: int
    pages: int
    bytes_copied: int
    submitted_ns: int
    ready_ns: int
    storage_bytes: int = 0
    cached_pages: int = 0
    recovered_pages: int = 0
    host_cache_ns: int = 0
    read_calls: int = 0
    disk_ns: int = 0
    upload_ns: int = 0
    staging_ns: int = 0
    pipeline_overlap_ns: int = 0
    staging_payload_bytes: int = 0
    staging_peak_bytes: int = 0
    shared_prefix_bytes: int = 0
    host_suffix_bytes: int = 0
    shared_read_pages: int = 0
    shared_upload_bytes: int = 0

    @property
    def ready_ms(self):
        return (self.ready_ns - self.submitted_ns) / 1_000_000


@dataclass
class _Request:
    request_id: int
    pages: tuple
    destination: int | tuple
    submitted_ns: int
    future: Future
    sent: int = 0
    copied: int = 0
    inflight: int = 0
    ready_ns: int = 0
    error: BaseException | None = None
    storage_bytes: int = 0
    cached_pages: int = 0
    recovered_pages: int = 0
    host_cache_ns: int = 0
    read_calls: int = 0
    disk_ns: int = 0
    upload_ns: int = 0
    staging_ns: int = 0
    intervals: dict | None = None
    priority_pages: int | None = None
    payload_sizes: tuple[int, ...] = ()
    staging_payload_bytes: int = 0
    staging_peak_bytes: int = 0
    prefix_keys: tuple[NZPrefixKey, ...] = ()
    shared_prefix_bytes: int = 0
    host_suffix_bytes: int = 0
    shared_read_pages: int = 0
    shared_upload_bytes: int = 0


@dataclass(frozen=True)
class _Arrivals:
    requests: tuple[_Request, ...]


@dataclass
class _ReadLease:
    pages: tuple[int, ...]
    references: int = 1
    waiting: list[_Chunk] | None = field(default_factory=list)
    cacheable: bool = False
    resident: bool = False


@dataclass
class _Chunk:
    request: _Request
    slot: LocalSource
    source: LocalSource
    begin: int
    end: int
    lease: _ReadLease | None = None
    offset: int = 0
    peer: _Chunk | None = None
    low_waiting: bool | None = None
    chunk_decision: str | None = None


class _HostRanges:
    """Allocate aligned, payload-sized spans of a shared host buffer."""

    def __init__(self, source):
        self._source = source
        self._free = [(0, source.stager.view.nbytes)]
        self.occupied_bytes = 0

    def reserve(self, size, *, leave=0):
        short_ranges = sum(end - start >= leave for start, end in self._free) if leave else 0
        for index, (start, end) in enumerate(self._free):
            if end - start < size:
                continue
            stop = start + size
            if short_ranges == 1 and end - start >= leave > end - stop:
                continue
            if stop == end:
                self._free.pop(index)
            else:
                self._free[index] = (stop, end)
            self.occupied_bytes += size
            return self._range_source(start, stop)
        return None

    def _range_source(self, start, stop):
        original = self._source
        stager = SimpleNamespace(address=original.stager.address + start,
                                 view=original.stager.view[start:stop])
        source = LocalSource(original.fd, stager, original.device, original.spec,
                             original.layout, original.page_count)
        source.host_cache = original.host_cache
        if original.mapped_address is not None:
            source.mapped_address = original.mapped_address + start
        return source

    def append(self, source):
        buffer = source.stager
        size = buffer.view.nbytes
        start = buffer.address - self._source.stager.address
        buffer.view.release()
        self.occupied_bytes -= size
        ranges = sorted((*self._free, (start, start + size)))
        self._free = []
        for begin, end in ranges:
            if self._free and self._free[-1][1] == begin:
                self._free[-1] = (self._free[-1][0], end)
            else:
                self._free.append((begin, end))


class _HostChunkCache(_HostRanges):
    """Retain contiguous SSD extents in the same arena used by reads and copies."""

    def __init__(self, source, reads):
        super().__init__(source)
        self._reads = reads
        self._resident = OrderedDict()

    def remember(self, source, lease):
        lease.resident = True
        self._resident[source] = lease

    def acquire(self, source):
        del self._resident[source]

    def reserve(self, size, *, leave=0):
        source = super().reserve(size, leave=leave)
        while source is None and self._resident:
            self._evict_prefix(size)
            source = super().reserve(size, leave=leave)
        return source

    def _evict_prefix(self, size):
        oldest, lease = self._resident.popitem(last=False)
        start = oldest.stager.address - self._source.stager.address
        width = oldest.stager.view.nbytes // len(lease.pages)
        preceding = next((end - free_start for free_start, end in self._free if end == start), 0)
        pages_needed = max(1, (size - preceding + width - 1) // width)
        for page in lease.pages[:pages_needed]:
            del self._reads[page]
        if pages_needed >= len(lease.pages):
            self.append(oldest)
            return

        cut = start + pages_needed * width
        end = start + oldest.stager.view.nbytes
        reclaimed = self._range_source(start, cut)
        remainder = self._range_source(cut, end)
        oldest.stager.view.release()
        lease.pages = lease.pages[pages_needed:]
        for pos, page in enumerate(lease.pages):
            self._reads[page] = lease, remainder, pos * width
        self.remember(remainder, lease)
        self._resident.move_to_end(remainder, last=False)
        self.append(reclaimed)

    def prime(self, pages, page_bytes):
        for page in pages:
            if page >= self._source.page_count:
                raise ValueError("cache seed page outside the KV file")
            source = self.reserve(page_bytes)
            try:
                source.read((page,))
            except BaseException:
                self.append(source)
                raise
            lease = _ReadLease((page,), references=0, waiting=None, cacheable=True)
            self._reads[page] = lease, source, 0
            self.remember(source, lease)

    def close(self):
        while self._resident:
            source, lease = self._resident.popitem()
            for page in lease.pages:
                del self._reads[page]
            self.append(source)


class ReloadScheduler:
    """Use a context manager with an initialized device and a page-first file."""

    def __init__(self, path, *, geometry, device, io="buffered", policy="superload",
                 read_workers=1, host_cache_pages=0, host_pool_pages=0,
                 chunk_pages=4, buffer_count=3, short_pages=4, priority_burst=4, max_requests=128,
                 first_chunk_pages=None, tail_chunk_pages=None, buffer_pages=None,
                 short_chunk_pages=None, min_chunk_pages=None, coalesce_scattered=False,
                 device_scatter_library=None, device_scatter_pages=4, pinned_bounce_pages=0,
                 cached_pages=(), parity_pairs=(), anchor_ttl_ms=50, parity_xor="python",
                 parity_reuse_staging=False, parity_keep_for_pending=False,
                 layout="page-first", pinned=False, track_overlap=False, device_scatter_async=False,
                 register_staging=False,
                 stripe_path=None, stripe_bytes=0, byte_staging=False, nz_page=None,
                 share_reads=False, share_h2d=False, contended_chunk_pages=None, read_chunk_policy=None):
        if io not in ("buffered", "direct") or policy not in ("superload", "fifo", "disk-hrrn", "chunk-rr"):
            raise ValueError("expected buffered/direct I/O and superload/fifo/disk-hrrn/chunk-rr policy")
        chunk_pages, buffer_count, short_pages, priority_burst, max_requests = (
            index(value) for value in (chunk_pages, buffer_count, short_pages, priority_burst, max_requests)
        )
        if min(chunk_pages, buffer_count, short_pages, priority_burst, max_requests) < 1:
            raise ValueError("scheduler limits must be positive")
        if min_chunk_pages is not None:
            min_chunk_pages = index(min_chunk_pages)
            if not 1 <= min_chunk_pages <= chunk_pages:
                raise ValueError("min_chunk_pages must be between 1 and chunk_pages")
            if policy != "superload" or first_chunk_pages is not None or tail_chunk_pages is not None:
                raise ValueError("min_chunk_pages requires SuperLoad without first or tail chunk overrides")
        if contended_chunk_pages is not None:
            contended_chunk_pages = index(contended_chunk_pages)
            if contended_chunk_pages < 1:
                raise ValueError("contended_chunk_pages must be positive")
            if (policy != "superload" or min_chunk_pages is not None
                    or first_chunk_pages is not None or tail_chunk_pages is not None or share_reads):
                raise ValueError("contended_chunk_pages requires SuperLoad without chunk overrides or read sharing")
        if read_chunk_policy is not None:
            read_chunk_policy.validate_scheduler(policy, read_workers, chunk_pages,
                                                 (min_chunk_pages, contended_chunk_pages,
                                                  first_chunk_pages, tail_chunk_pages))
        first_chunk_pages = chunk_pages if first_chunk_pages is None else index(first_chunk_pages)
        tail_chunk_pages = chunk_pages if tail_chunk_pages is None else index(tail_chunk_pages)
        short_chunk_pages = chunk_pages if short_chunk_pages is None else index(short_chunk_pages)
        largest_chunk = max(chunk_pages, first_chunk_pages, tail_chunk_pages, short_chunk_pages,
                            contended_chunk_pages or 0)
        buffer_pages = largest_chunk if buffer_pages is None else index(buffer_pages)
        if min(first_chunk_pages, tail_chunk_pages, short_chunk_pages) < 1 or buffer_pages < largest_chunk:
            raise ValueError("chunk sizes must be positive and fit in each host buffer")
        if io == "direct" and (not hasattr(os, "O_DIRECT") or geometry.page_bytes % mmap.PAGESIZE):
            raise ValueError("Direct I/O requires Linux and aligned KV pages")
        device_scatter_pages = index(device_scatter_pages)
        if device_scatter_pages < 1:
            raise ValueError("device_scatter_pages must be positive")
        pinned_bounce_pages = index(pinned_bounce_pages)
        if pinned_bounce_pages < 0:
            raise ValueError("pinned_bounce_pages must be nonnegative")
        self._path = path
        self._geometry = geometry
        self._device = device
        if layout not in LAYOUTS:
            raise ValueError(f"unknown KV layout: {layout}")
        self._io = io
        self._layout = layout
        self._pinned = pinned
        register_staging = register_staging or bool(host_pool_pages and device_scatter_async and not pinned)
        self._register_staging = register_staging
        self._track_overlap = track_overlap
        self._policy = policy
        self._chunk_pages = chunk_pages
        self._min_chunk_pages = min_chunk_pages
        self._contended_chunk_pages = contended_chunk_pages
        self._read_chunk_policy = read_chunk_policy
        self._short_chunk_pages = short_chunk_pages
        self._first_chunk_pages = first_chunk_pages
        self._tail_chunk_pages = tail_chunk_pages
        self._buffer_pages = buffer_pages
        self._host_cache_pages = index(host_cache_pages)
        if self._host_cache_pages < 0:
            raise ValueError("host_cache_pages must be nonnegative")
        self._read_workers = index(read_workers)
        if self._read_workers < 1 or (not byte_staging and self._read_workers > buffer_count):
            raise ValueError("read_workers must be positive and fit fixed staging slots")
        if self._read_workers > 1 and policy != "superload":
            raise ValueError("parallel reads require SuperLoad")
        self._buffer_count = buffer_count
        self._short_pages = short_pages
        self._priority_burst = priority_burst
        self._max_requests = max_requests
        self._coalesce_scattered = coalesce_scattered
        self._device_scatter_library = device_scatter_library
        self._device_scatter_pages = min(device_scatter_pages, largest_chunk)
        if device_scatter_async and not device_scatter_library:
            raise ValueError("asynchronous scatter requires a device scatter library")
        if register_staging and (pinned or not device_scatter_async):
            raise ValueError("registering host staging requires ordinary mapped memory and asynchronous scatter")
        self._device_scatter_async = device_scatter_async
        self._device_scatter = None
        self._pinned_bounce_pages = min(pinned_bounce_pages, largest_chunk)
        self._pinned_bounce = None
        cache = PageCache(parity_pairs, cached_pages, anchor_ttl_ms, parity_xor)
        if stripe_path is not None and (layout != "page-first" or cache.pairs
                                        or not 0 < stripe_bytes < geometry.page_bytes
                                        or (io == "direct" and stripe_bytes % mmap.PAGESIZE)):
            raise ValueError("mixed reload requires aligned page-first files with uncoded host pages")
        self._stripe_path = stripe_path
        self._stripe_bytes = stripe_bytes
        if byte_staging and (policy != "superload" or pinned_bounce_pages):
            raise ValueError("byte staging requires SuperLoad without a pinned bounce buffer")
        self._byte_staging = byte_staging
        self._host_pool_pages = index(host_pool_pages)
        if self._host_pool_pages and (
            not byte_staging or layout != "page-first" or stripe_path or cache.pairs or host_cache_pages
            or self._host_pool_pages < buffer_pages * buffer_count
            or len(cache.cached_pages) > self._host_pool_pages
        ):
            raise ValueError("a shared host pool requires whole raw pages and must fit the read budget and seed pages")
        self._short_staging_reserve = 0
        if byte_staging and self._read_workers > 1:
            self._short_staging_reserve = min(short_chunk_pages, buffer_pages * buffer_count - largest_chunk)
        if nz_page is not None and (not byte_staging or nz_page.suffix_bytes != stripe_bytes
                                    or nz_page.page_bytes != geometry.page_bytes):
            raise ValueError("NZ prefix sharing requires matching whole pages and aligned suffixes")
        self._nz_page = nz_page
        self._prefix_scatter = None
        self._stripe_fd = None
        if self._host_cache_pages and (cache.pairs or stripe_path or layout != "page-first"
                                       or len(cache.cached_pages) > self._host_cache_pages):
            raise ValueError("read-through caching requires a page-first file and room for the seed pages")
        self._host_cache_seed = cache.cached_pages if self._host_cache_pages else ()
        self._pool_seed = cache.cached_pages if self._host_pool_pages else ()
        self._page_cache = cache if cache.pairs or (
            cache.cached_pages and not (self._host_cache_pages or self._host_pool_pages)) else None
        if share_reads and (policy != "superload" or layout != "page-first" or stripe_path or cache.pairs):
            raise ValueError("shared reads require SuperLoad with whole, uncoded page-first KV")
        if share_h2d and (not share_reads or not device_scatter_library):
            raise ValueError("one-to-many uploads require shared reads and a device scatter library")
        self._live_reads = {} if share_reads or self._host_pool_pages else None
        self._share_h2d = share_h2d
        if self._read_workers > 1 and (cache.pairs or (self._page_cache and not byte_staging) or track_overlap):
            raise ValueError("parallel reads do not support parity, fixed-slot page caching, or overlap instrumentation")
        self._parity_range_pages = largest_chunk if parity_reuse_staging and cache.pairs else 0
        self._parity_keep_for_pending = parity_keep_for_pending and bool(cache.pairs)
        self._lock = Lock()
        self._events = Queue()
        self._destinations = {}
        self._next_id = 0
        self._thread = None
        self._closed = False
        self._resources = ExitStack()

    def __enter__(self):
        with self._lock, ExitStack() as stack:
            if self._thread is not None or self._closed:
                raise RuntimeError("scheduler instances can only be opened once")
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
            if self._io == "direct":
                flags |= os.O_DIRECT
            fd = os.open(self._path, flags)
            stack.callback(os.close, fd)
            page_bytes = self._geometry.page_bytes
            self._page_count, remainder = divmod(os.fstat(fd).st_size, page_bytes)
            if not self._page_count or remainder:
                raise ValueError("KV file must contain a whole number of pages")
            if self._stripe_path is not None:
                self._stripe_fd = os.open(self._stripe_path, flags)
                stack.callback(os.close, self._stripe_fd)
                if os.fstat(self._stripe_fd).st_size != self._page_count * self._stripe_bytes:
                    raise ValueError("stripe file does not match the KV file")
            host_cache = None
            if self._host_cache_pages:
                host_cache = HostPageCache(min(self._host_cache_pages, self._page_count), page_bytes)
                stack.callback(host_cache.close)
                host_cache.prime(fd, self._host_cache_seed, self._page_count)
            sources = []
            for _ in range(1 if self._byte_staging else self._buffer_count):
                size = self._buffer_pages * page_bytes * (self._buffer_count if self._byte_staging else 1)
                if self._host_pool_pages:
                    size = self._host_pool_pages * page_bytes
                if self._pinned:
                    buffer = stage_buffer(stack, self._device, size, pinned=True)
                else:
                    buffer = HostBuffer(size)
                    stack.callback(buffer.close)
                mapped = None
                if self._share_h2d and isinstance(self._device, Ascend):
                    try:
                        mapped = stack.enter_context(self._device.register_host(buffer.address, size, mapped=True))
                    except (AttributeError, RuntimeError):
                        # The pair kernel can also broadcast from a single HBM staging copy.
                        pass
                if self._register_staging and mapped is None:
                    stack.enter_context(self._device.register_host(buffer.address, size))
                source = LocalSource(fd, buffer, self._device, self._geometry, self._layout, self._page_count)
                source.host_cache = host_cache
                source.mapped_address = mapped
                sources.append(source)
                if self._parity_range_pages:
                    self._page_cache.split_staging_slot(stack, source, self._parity_range_pages * page_bytes)
            if self._page_cache is not None:
                self._page_cache.prime(stack, sources[0])
            self._reader = stack.enter_context(ThreadPoolExecutor(max_workers=self._read_workers))
            self._writer = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            self._upload_context = None
            if isinstance(self._device, Ascend):
                context = C.c_void_p()
                self._device.lib.aclrtGetCurrentContext.argtypes = [C.POINTER(C.c_void_p)]
                self._device.lib.aclrtSetCurrentContext.argtypes = [C.c_void_p]
                self._device.call("aclrtGetCurrentContext", C.byref(context))
                self._upload_context = context
            if self._device_scatter_library is not None:
                self._device_scatter = stack.enter_context(DeviceScatter(
                    self._device, self._device_scatter_library, page_bytes, self._device_scatter_pages,
                    async_copy=self._device_scatter_async,
                    source_pinned=self._register_staging or bool(self._host_pool_pages and self._pinned)))
                if self._share_h2d and not self._device_scatter.can_share:
                    raise ValueError("the scatter library must export superload_scatter_pair")
                if self._nz_page is not None:
                    self._prefix_scatter = stack.enter_context(DeviceScatter(
                        self._device, self._device_scatter_library, page_bytes, 1))
            if self._pinned_bounce_pages:
                self._pinned_bounce = stage_buffer(stack, self._device, self._pinned_bounce_pages * page_bytes, pinned=True)
            if self._host_pool_pages:
                free = _HostChunkCache(sources[0], self._live_reads)
                stack.callback(free.close)
                free.prime(self._pool_seed, page_bytes)
            else:
                free = _HostRanges(sources[0]) if self._byte_staging else deque(sources)
            thread = Thread(target=self._run, args=(free,), name="superload")
            thread.start()
            self._thread = thread
            self._resources = stack.pop_all()
        return self

    def submit(self, pages, destination) -> Future[ReloadResult]:
        """Copy pages in caller order and notify after the final device write."""
        submitted_ns = perf_counter_ns()
        pages = tuple(index(page) for page in pages)
        destination = index(destination)
        if not pages or destination <= 0:
            raise ValueError("expected at least one page and a valid destination address")
        regions = ((destination, destination + len(pages) * self._geometry.page_bytes),)
        return self._submit(pages, destination, regions, submitted_ns)

    def submit_batch(self, reloads) -> tuple[Future[ReloadResult], ...]:
        """Enqueue contiguous reloads arriving at the same time before choosing a read."""
        submitted_ns = perf_counter_ns()
        batch = []
        for pages, destination in reloads:
            pages = tuple(index(page) for page in pages)
            destination = index(destination)
            if not pages or destination <= 0:
                raise ValueError("expected at least one page and a valid destination address")
            regions = ((destination, destination + len(pages) * self._geometry.page_bytes),)
            batch.append((pages, destination, regions, None, (), ()))
        if not batch:
            raise ValueError("expected at least one simultaneous reload")
        return self._submit_requests(batch, submitted_ns)

    def submit_scattered(self, pages, destinations) -> Future[ReloadResult]:
        """Copy each file page into its ordered sequence of (address, length) spans."""
        return self._submit_spans(pages, destinations, lengths=(self._geometry.page_bytes,))

    def copy_nz_prefix(self, source, target):
        source = self._nz_page.spans(source)
        target = self._nz_page.spans(target)
        if self._prefix_scatter is None or not self._prefix_scatter.copy(source, target):
            for (left, size), (right, _) in zip(source, target, strict=True):
                self._device.copy(right, left, size)

    def submit_mixed(self, pages, destinations, *, logical_pages, prefix_keys=(), submitted_ns=None):
        """Copy whole pages or packed slices in one pipeline, optionally sharing staged NZ prefixes."""
        if self._stripe_path is None or not logical_pages >= 1:
            raise ValueError("mixed reload requires a stripe file and a positive logical size")
        return self._submit_spans(pages, destinations, lengths=(self._geometry.page_bytes, self._stripe_bytes),
                                  logical_pages=logical_pages, prefix_keys=prefix_keys, submitted_ns=submitted_ns)

    def _submit_spans(self, pages, destinations, *, lengths, logical_pages=None, prefix_keys=(), submitted_ns=None):
        if submitted_ns is None:
            submitted_ns = perf_counter_ns()
        pages = tuple(index(page) for page in pages)
        destinations = tuple(tuple((index(address), index(size)) for address, size in spans)
                             for spans in destinations)
        if not pages or len(destinations) != len(pages):
            raise ValueError("expected a destination span list for each source page")
        regions = []
        sizes = []
        for spans in destinations:
            if any(address <= 0 or size <= 0 for address, size in spans):
                raise ValueError("expected positive destination addresses and span lengths")
            size = sum(size for _, size in spans)
            if size not in lengths:
                raise ValueError("destination spans must cover exactly one page or a supported stripe")
            sizes.append(size)
            regions.extend((address, address + size) for address, size in spans)
        regions.sort()
        if self._overlap(regions):
            raise ValueError("destination spans overlap")
        if prefix_keys and (self._nz_page is None or len(prefix_keys) != len(pages)):
            raise ValueError("NZ prefix keys must correspond to destination pages")
        packed = logical_pages is not None or self._byte_staging
        return self._submit(pages, destinations, tuple(regions), submitted_ns, priority_pages=logical_pages,
                            payload_sizes=tuple(sizes) if packed else (), prefix_keys=tuple(prefix_keys))

    @staticmethod
    def _overlap(regions):
        previous_end = 0
        for start, end in regions:
            if start < previous_end:
                return True
            previous_end = end
        return False

    def _submit(self, pages, destination, regions, submitted_ns, *, priority_pages=None, payload_sizes=(),
                prefix_keys=()):
        return self._submit_requests(
            ((pages, destination, regions, priority_pages, payload_sizes, prefix_keys),), submitted_ns
        )[0]

    def _submit_requests(self, batch, submitted_ns):
        if self._byte_staging and any(not payload_sizes for _, _, _, _, payload_sizes, _ in batch):
            raise ValueError("byte staging requires destinations expressed as spans")
        with self._lock:
            if self._thread is None or self._closed:
                raise RuntimeError("scheduler is not open")
            if any(min(pages) < 0 or max(pages) >= self._page_count for pages, *_ in batch):
                raise ValueError("page outside the KV file")
            if len(self._destinations) + len(batch) > self._max_requests:
                raise BufferError("maximum outstanding reload requests reached")
            occupied_regions = list(self._destinations.values())
            for _, _, regions, _, _, _ in batch:
                if any(self._overlap(merge(regions, occupied)) for occupied in occupied_regions):
                    raise ValueError("destination overlaps an outstanding reload")
                occupied_regions.append(regions)
            arrivals = []
            for pages, destination, regions, priority_pages, payload_sizes, prefix_keys in batch:
                future = Future()
                future.set_running_or_notify_cancel()
                request_id = self._next_id
                self._next_id += 1
                self._destinations[request_id] = regions
                intervals = {"read": [], "copy": []} if self._track_overlap else None
                arrivals.append(_Request(request_id, pages, destination, submitted_ns, future,
                                         intervals=intervals, priority_pages=priority_pages,
                                         payload_sizes=payload_sizes, prefix_keys=prefix_keys))
            self._events.put(_Arrivals(tuple(arrivals)))
            return tuple(request.future for request in arrivals)

    def close(self):
        """Drain submitted work and release staging buffers and the file."""
        if current_thread() is self._thread:
            raise RuntimeError("close must be called outside a completion callback")
        with self._lock:
            if not self._closed:
                self._closed = True
                self._events.put(None)
            thread = self._thread
        if thread is not None:
            thread.join()
        with self._lock:
            self._resources.close()

    def __exit__(self, *exc):
        self.close()

    def _is_short(self, request):
        pages = len(request.pages) if request.priority_pages is None else request.priority_pages
        return pages <= self._short_pages

    def _select(self, candidates, request_of, streak):
        first = candidates[0]
        if self._policy != "superload":
            return first, 0
        short = next((candidate for candidate in candidates if self._is_short(request_of(candidate))), None)
        high = next((candidate for candidate in candidates if not self._is_short(request_of(candidate))), None)
        if short is not None and high is not None:
            if streak < self._priority_burst:
                return short, streak + 1
            return high, 0
        return first, 0

    @staticmethod
    def _timed(intervals, work, *args):
        start = perf_counter_ns()
        result = work(*args)
        intervals.append((start, perf_counter_ns()))
        return result

    def _enqueue(self, stage, chunk, executor, work, *args):
        intervals = chunk.request.intervals
        if intervals is None:
            future = executor.submit(work, *args)
        else:
            future = executor.submit(self._timed, intervals[stage], work, *args)
        future.add_done_callback(lambda finished: self._events.put((stage, chunk, finished)))

    def _upload(self, chunk):
        start = perf_counter_ns()
        if self._device_scatter is not None:
            self._device_scatter.check_completion()
        if self._upload_context is not None:
            self._device.call("aclrtSetCurrentContext", self._upload_context)
            self._upload_context = None
        page_bytes = self._geometry.page_bytes
        destination = chunk.request.destination
        if isinstance(destination, int):
            amount = (chunk.end - chunk.begin) * page_bytes
            target = destination + chunk.begin * page_bytes
            if chunk.offset:
                self._device.upload(target, chunk.source.stager.address + chunk.offset, amount)
            else:
                chunk.source.upload(target, amount)
        else:
            stager = chunk.source.stager
            pages = destination[chunk.begin:chunk.end]
            address = stager.address + chunk.offset
            mapped = chunk.source.mapped_address
            if mapped is not None:
                mapped += chunk.offset
            if chunk.peer is not None:
                peer = chunk.peer
                targets = peer.request.destination[peer.begin:peer.end]
                if self._device_scatter.upload_shared(address, pages, targets, mapped_source=mapped):
                    now = perf_counter_ns()
                    return now, now - start, (chunk.end - chunk.begin) * page_bytes
                self._upload_spans(address, targets)
            if self._device_scatter is not None and self._device_scatter.upload(address, pages, mapped_source=mapped):
                now = perf_counter_ns()
                return now, now - start
            elif chunk.request.payload_sizes:
                self._upload_spans(address, pages)
            elif self._pinned_bounce is not None:
                self._upload_via_pinned(address, pages)
            elif not (chunk.lease is None and self._coalesce_scattered and self._try_coalesced_upload(stager, pages)):
                self._upload_spans(address, pages)
        now = perf_counter_ns()
        return now, now - start

    def _upload_spans(self, source, pages):
        for spans in pages:
            for address, size in spans:
                self._device.upload(address, source, size)
                source += size

    def _upload_via_pinned(self, source, pages):
        capacity = self._pinned_bounce_pages
        pinned = self._pinned_bounce.address
        for start in range(0, len(pages), capacity):
            batch = pages[start:start + capacity]
            amount = len(batch) * self._geometry.page_bytes
            C.memmove(pinned, source, amount)
            self._upload_spans(pinned, batch)
            source += amount

    def _try_coalesced_upload(self, stager, pages):
        source = stager.address
        page_bytes = self._geometry.page_bytes
        payload = len(pages) * page_bytes
        widths = tuple(size for _, size in pages[0])
        scratch_bytes = stager.view.nbytes - payload
        if (len(pages) == 1 or scratch_bytes < 2 * min(widths)
                or any(tuple(size for _, size in spans) != widths for spans in pages[1:])):
            return False

        scratch = source + payload
        # The unused end of the slot is private until this synchronous upload completes.
        # Reuse it one destination run at a time while keeping the file page order intact.
        for plane, width in enumerate(widths):
            capacity = max(1, scratch_bytes // width)
            first = 0
            while first < len(pages):
                destination = pages[first][plane][0]
                end = first + 1
                limit = min(first + capacity, len(pages))
                while end < limit and pages[end][plane][0] == destination + (end - first) * width:
                    end += 1
                if end == first + 1:
                    self._device.upload(destination, source + first * page_bytes, width)
                else:
                    for page in range(first, end):
                        C.memmove(scratch + (page - first) * width, source + page * page_bytes, width)
                    self._device.upload(destination, scratch, (end - first) * width)
                first = end
            source += width
        return True

    def _release(self, chunk, free):
        if chunk.lease is not None:
            chunk.lease.references -= 1
            if chunk.lease.references:
                return
            if chunk.lease.cacheable:
                free.remember(chunk.slot, chunk.lease)
                return
            for page in chunk.lease.pages:
                del self._live_reads[page]
        free.append(chunk.slot)

    def _share_pending_reads(self, pending, staged, free):
        for request in pending.values():
            while request.error is None and request.sent < len(request.pages):
                begin = request.sent
                entry = self._live_reads.get(request.pages[begin])
                if entry is None:
                    break
                lease, source, offset = entry
                width = self._geometry.page_bytes
                end = begin + 1
                limit = self._short_chunk_pages if self._is_short(request) else self._chunk_pages
                while end < min(begin + limit, len(request.pages)):
                    following = self._live_reads.get(request.pages[end])
                    if following is None or following[1] is not source or following[2] != offset + (end - begin) * width:
                        break
                    end += 1
                chunk = _Chunk(request, source, source, begin, end, lease, offset)
                if lease.references == 0:
                    free.acquire(source)
                lease.references += 1
                request.inflight += 1
                request.sent = end
                request.cached_pages += end - begin
                if not lease.resident:
                    request.shared_read_pages += end - begin
                if lease.waiting is None:
                    staged.append(chunk)
                else:
                    lease.waiting.append(chunk)

    def _read_end(self, request, begin, end):
        pages = set()
        for pos in range(begin, end):
            page = request.pages[pos]
            if page in pages or page in self._live_reads:
                return pos
            pages.add(page)
        return end

    def _take_shared_upload(self, chunk, staged):
        count = chunk.end - chunk.begin
        if (not self._share_h2d or not self._device_scatter.can_share
                or chunk.lease is None or count > self._device_scatter_pages
                or isinstance(chunk.request.destination, int)):
            return
        # A shared launch has one completion event. Across priority classes,
        # add at most one page to the selected copy's work.
        width = self._geometry.page_bytes
        for pos, peer in enumerate(staged):
            if peer.lease is not chunk.lease or isinstance(peer.request.destination, int):
                continue
            if count > 1 and self._is_short(chunk.request) != self._is_short(peer.request):
                continue
            page_offset = (chunk.offset - peer.offset) // width
            begin = peer.begin + page_offset
            end = begin + count
            if not peer.begin <= begin or end > peer.end:
                continue
            leftovers = []
            if begin > peer.begin:
                leftovers.append(replace(peer, end=begin))
            if end < peer.end:
                leftovers.append(replace(peer, begin=end, offset=chunk.offset + count * width))
            staged[pos:pos + 1] = leftovers
            peer.lease.references += len(leftovers)
            peer.request.inflight += len(leftovers)
            chunk.peer = replace(peer, begin=begin, end=end, offset=chunk.offset)
            return

    def _finish(self, chunk, result, reading, free, staged, *, second_target=False):
        request = chunk.request
        try:
            value = result.result()
        except BaseException as error:
            if reading and chunk.lease is not None:
                for consumer in chunk.lease.waiting:
                    consumer.request.error = consumer.request.error or error
                    consumer.request.inflight -= 1
                    self._release(consumer, free)
                chunk.lease.waiting = None
            if request.error is None:
                request.error = error
        else:
            if reading and chunk.lease is not None:
                staged.extend(chunk.lease.waiting)
                chunk.lease.waiting = None
                chunk.lease.cacheable = bool(self._host_pool_pages)
            if reading:
                if self._page_cache is not None and not request.payload_sizes:
                    value, originals = value
                    self._page_cache.remember(chunk.source, originals)
                request.shared_prefix_bytes += value.get("shared_prefix_bytes", 0)
                request.host_suffix_bytes += value.get("host_suffix_bytes", 0)
                request.storage_bytes += value["storage_bytes"]
                request.cached_pages += value["cached_pages"]
                request.recovered_pages += value["recovered_pages"]
                request.host_cache_ns += value["host_cache_ns"]
                request.read_calls += value["read_calls"]
                request.disk_ns += value["disk_ns"]
                request.staging_ns += value.get("staging_ns", 0)
            if reading and request.error is None:
                staged.append(chunk)
                return
            if not reading:
                request.copied += chunk.end - chunk.begin
                request.ready_ns, upload_ns = value[:2]
                request.upload_ns += upload_ns
                if second_target and len(value) == 3:
                    request.shared_upload_bytes += value[2]
        request.inflight -= 1
        self._release(chunk, free)

    @staticmethod
    def _pipeline_overlap(intervals):
        if intervals is None:
            return 0
        reads, copies = intervals["read"], intervals["copy"]
        read = copy = overlap = 0
        while read < len(reads) and copy < len(copies):
            read_start, read_end = reads[read]
            copy_start, copy_end = copies[copy]
            overlap += max(0, min(read_end, copy_end) - max(read_start, copy_start))
            if read_end < copy_end:
                read += 1
            else:
                copy += 1
        return overlap

    def _retire(self, pending, staged, free):
        for chunk in staged[:]:
            if chunk.request.error is not None:
                staged.remove(chunk)
                chunk.request.inflight -= 1
                self._release(chunk, free)
        for request in tuple(pending.values()):
            if request.inflight or (request.error is None and request.copied != len(request.pages)):
                continue
            del pending[request.request_id]
            with self._lock:
                del self._destinations[request.request_id]
            if request.error is not None:
                request.future.set_exception(request.error)
            else:
                pages = len(request.pages)
                bytes_copied = sum(request.payload_sizes) if request.payload_sizes else pages * self._geometry.page_bytes
                request.future.set_result(ReloadResult(request.request_id, pages, bytes_copied,
                                                       request.submitted_ns, request.ready_ns, request.storage_bytes,
                                                       request.cached_pages, request.recovered_pages,
                                                       request.host_cache_ns, request.read_calls, request.disk_ns,
                                                       request.upload_ns, request.staging_ns,
                                                       self._pipeline_overlap(request.intervals),
                                                       request.staging_payload_bytes, request.staging_peak_bytes,
                                                       request.shared_prefix_bytes, request.host_suffix_bytes,
                                                       request.shared_read_pages, request.shared_upload_bytes))

    def _staged_prefixes(self, request, begin, end, chunks, raw_pages):
        """Copy from the still-owned read buffer before its producer can release it."""
        if not request.prefix_keys:
            return {}
        whole = self._geometry.page_bytes
        candidates = defaultdict(dict)
        for chunk in chunks:
            donor = chunk.request
            if not donor.prefix_keys or donor.error is not None:
                continue
            offset = 0
            for pos in range(chunk.begin, chunk.end):
                size = donor.payload_sizes[pos]
                if size == whole:
                    key = donor.prefix_keys[pos]
                    candidates[key.shared][key.page] = (chunk.source.stager, offset)
                offset += size
        prefixes = {}
        for pos in range(begin, end):
            key = request.prefix_keys[pos]
            donor = next((candidate for page, candidate in candidates.get(key.shared, {}).items()
                          if page != key.page), None)
            if donor is not None and request.payload_sizes[pos] == whole and request.pages[pos] not in raw_pages:
                stager, offset = donor
                prefixes[pos - begin] = self._nz_page.pack(stager.view[offset:offset + whole])
        return prefixes

    def _run(self, free):
        pending = {}
        staged = []
        closing = False
        reading = 0
        reading_pages = 0
        long_reading_pages = 0
        read_budget = self._buffer_pages * self._buffer_count
        writing = None
        read_streak = copy_streak = 0
        short_completed = False
        min_chunk_pages = self._min_chunk_pages
        high_chunk_pages = self._chunk_pages
        quiet_rounds = 0
        low_arrived_this_round = False
        read_chunk_policy = self._read_chunk_policy
        low_arrivals = deque()
        while not closing or pending:
            event = self._events.get()
            admitted_ns = None
            if event is None:
                closing = True
            elif isinstance(event, _Arrivals):
                if not pending:
                    short_completed = False
                    high_chunk_pages = self._chunk_pages
                    quiet_rounds = 0
                    low_arrived_this_round = False
                admitted_ns = perf_counter_ns() if read_chunk_policy is not None else None
                for request in event.requests:
                    pending[request.request_id] = request
                    if self._is_short(request):
                        if min_chunk_pages is not None:
                            high_chunk_pages = max(min_chunk_pages, high_chunk_pages // 2)
                            quiet_rounds = 0
                            low_arrived_this_round = True
            else:
                stage, chunk, result = event
                if stage == "read":
                    reading -= 1
                    pages_read = chunk.end - chunk.begin
                    reading_pages -= pages_read
                    if not self._is_short(chunk.request):
                        long_reading_pages -= pages_read
                    if self._policy == "chunk-rr":
                        # Requests that arrived during this read get a turn before it repeats.
                        request_id = chunk.request.request_id
                        pending[request_id] = pending.pop(request_id)
                else:
                    writing = None
                self._finish(chunk, result, stage == "read", free, staged)
                if stage == "copy" and chunk.peer is not None:
                    self._finish(chunk.peer, result, False, free, staged, second_target=True)
                    if min_chunk_pages is None and self._is_short(chunk.peer.request):
                        short_completed |= chunk.peer.request.copied == len(chunk.peer.request.pages)
                request = chunk.request
                if (min_chunk_pages is not None and stage == "read" and request.error is None
                        and not self._is_short(request)):
                    if low_arrived_this_round:
                        low_arrived_this_round = False
                    elif high_chunk_pages < self._chunk_pages:
                        quiet_rounds += 1
                        if quiet_rounds == 2:
                            high_chunk_pages = self._chunk_pages
                            quiet_rounds = 0
                elif (min_chunk_pages is None and stage == "copy" and request.error is None
                        and self._is_short(request)
                        and request.copied == len(request.pages)):
                    short_completed = True
                self._retire(pending, staged, free)

            if self._live_reads is not None:
                self._share_pending_reads(pending, staged, free)
            if admitted_ns is not None:
                # A fully shared arrival does not need its own turn on the SSD reader.
                low_arrivals.extend(admitted_ns for request in event.requests
                                    if self._is_short(request) and request.sent < len(request.pages))
            if staged and not writing:
                chunk, copy_streak = self._select(staged, lambda item: item.request, copy_streak)
                staged.remove(chunk)
                self._take_shared_upload(chunk, staged)
                self._enqueue("copy", chunk, self._writer, self._upload, chunk)
                writing = chunk

            # A reader owns its slot until the matching upload or failure.
            # Finish in any order, but never retire a request with live chunks.
            long_budget_blocked = False
            while pending and free and reading < self._read_workers:
                candidates = list(pending.values())
                if self._policy == "fifo":
                    candidates = candidates[:1]
                elif self._policy == "disk-hrrn":
                    active = next((item for item in candidates if item.sent), None)
                    if active is None:
                        now = perf_counter_ns()
                        active = max(candidates, key=lambda item: disk_priority(
                            now - item.submitted_ns, len(item.pages)))
                    candidates = [active]
                eligible = [request for request in candidates if request.error is None
                            and request.sent < len(request.pages)
                            and (not long_budget_blocked or self._is_short(request))]
                if eligible:
                    request, next_read_streak = self._select(eligible, lambda item: item, read_streak)
                    short = self._is_short(request)
                    begin = request.sent
                    pages = self._short_chunk_pages
                    low_waiting = None
                    chunk_decision = None
                    read_limit = None
                    if not short:
                        pages = high_chunk_pages
                        if read_chunk_policy is not None:
                            now = perf_counter_ns()
                            while low_arrivals and low_arrivals[0] < now - read_chunk_policy.history_ns:
                                low_arrivals.popleft()
                            low_waiting = any(self._is_short(item) for item in eligible)
                            read_limit = min(begin + self._chunk_pages, len(request.pages))
                            if self._live_reads is not None:
                                read_limit = self._read_end(request, begin, read_limit)
                            pages, chunk_decision = read_chunk_policy.select(
                                read_limit - begin, low_waiting, len(low_arrivals),
                            )
                        elif self._contended_chunk_pages is not None:
                            low_waiting_read = any(self._is_short(item) for item in eligible)
                            low_waiting_copy = any(self._is_short(item.request) for item in staged
                                                   if item.request.error is None)
                            low_waiting = low_waiting_read or low_waiting_copy
                            if low_waiting:
                                pages = self._contended_chunk_pages
                        elif min_chunk_pages is None:
                            if begin == 0:
                                pages = self._first_chunk_pages
                            elif short_completed and not any(
                                self._is_short(other) for other in pending.values()
                            ):
                                pages = self._tail_chunk_pages
                    end = min(begin + pages, len(request.pages))
                    if self._live_reads is not None and read_limit is None:
                        end = self._read_end(request, begin, end)
                    file_pages = request.pages[begin:end]
                    page_count = len(file_pages)
                    if self._host_pool_pages:
                        if (reading_pages + page_count > read_budget or
                                (not short and long_reading_pages + page_count >
                                 read_budget - self._short_staging_reserve)):
                            if short:
                                break
                            # A queued short read can still use its reserved budget.
                            long_budget_blocked = True
                            continue
                    if request.payload_sizes:
                        sizes = request.payload_sizes[begin:end]
                        if self._byte_staging:
                            amount = sum(sizes)
                            # Keep staging for a late short request while several long reads run.
                            leave = self._short_staging_reserve * self._geometry.page_bytes
                            if leave and any(self._is_short(item) for item in eligible):
                                leave = 0
                            slot = source = free.reserve(amount, leave=leave)
                            if slot is None:
                                break
                            request.staging_payload_bytes += amount
                            request.staging_peak_bytes = max(request.staging_peak_bytes, free.occupied_bytes)
                        else:
                            slot = source = free.popleft()
                        read = source.read_mixed
                        raw_pages = self._page_cache.raw_pages if self._page_cache else {}
                        chunks = (*staged, writing) if writing is not None else staged
                        prefixes = self._staged_prefixes(request, begin, end, chunks, raw_pages)
                        args = (file_pages, sizes, self._stripe_fd, raw_pages, self._nz_page, prefixes)
                    elif self._page_cache is None:
                        slot = source = free.popleft()
                        read, args = source.read, (file_pages,)
                    else:
                        waiting = ()
                        if self._parity_keep_for_pending:
                            waiting = ((page, item.submitted_ns) for item in pending.values() if item.error is None
                                       for page in item.pages[item.sent:])
                        slot, source, anchors = self._page_cache.take_source(free, file_pages, waiting)
                        read, args = self._page_cache.read, (source, file_pages, anchors)
                    chunk = _Chunk(request, slot, source, begin, end, low_waiting=low_waiting,
                                   chunk_decision=chunk_decision)
                    read_streak = next_read_streak
                    request.sent = end
                    request.inflight += 1
                    if self._live_reads is not None:
                        chunk.lease = _ReadLease(file_pages)
                        width = self._geometry.page_bytes
                        self._live_reads.update({page: (chunk.lease, source, pos * width)
                                                 for pos, page in enumerate(file_pages)})
                        self._share_pending_reads(pending, staged, free)
                    self._enqueue("read", chunk, self._reader, read, *args)
                    reading += 1
                    reading_pages += page_count
                    if not short:
                        long_reading_pages += page_count
                else:
                    break
