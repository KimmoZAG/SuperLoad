"""Long-lived scheduling of independent reloads from a page-first KV file."""

from __future__ import annotations

import ctypes as C
import mmap
import os
from bisect import bisect_right
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from heapq import merge
from operator import index
from queue import Queue
from threading import Lock, Thread, current_thread
from time import perf_counter_ns

from .hardware.device import Ascend, HostBuffer
from .schemes.host_cache import HostPageCache
from .schemes.local import LocalSource


@dataclass(frozen=True)
class ReloadResult:
    request_id: int
    pages: int
    bytes_copied: int
    submitted_ns: int
    ready_ns: int
    storage_bytes: int = 0
    cached_pages: int = 0

    @property
    def ready_ms(self):
        return (self.ready_ns - self.submitted_ns) / 1_000_000


@dataclass(frozen=True)
class _SpanLayout:
    """Original destination boundaries in the logical, ordered byte stream."""

    offsets: tuple[int, ...]
    spans: tuple[tuple[int, int], ...]

    def window(self, begin, end):
        # The staging slot contains exactly [begin, end). Never cross into
        # another allocation, even if two device addresses happen to touch.
        i = bisect_right(self.offsets, begin) - 1
        while begin < end:
            address, length = self.spans[i]
            skip = begin - self.offsets[i]
            size = min(length - skip, end - begin)
            yield address + skip, size
            begin += size
            i += 1


@dataclass
class _Request:
    request_id: int
    pages: tuple
    destination: int | tuple | _SpanLayout
    submitted_ns: int
    future: Future
    storage_bytes: int = 0
    cached_pages: int = 0
    sent: int = 0
    copied: int = 0
    inflight: int = 0
    ready_ns: int = 0
    error: BaseException | None = None


@dataclass
class _Chunk:
    request: _Request
    source: LocalSource
    begin: int
    end: int


class ReloadScheduler:
    """Use a context manager with an initialized device and a page-first file."""

    def __init__(self, path, *, geometry, device, io="buffered", policy="superload",
                 read_workers=1, host_cache_pages=0,
                 chunk_pages=4, buffer_count=3, short_pages=4, priority_burst=4, max_requests=128,
                 first_chunk_pages=None, tail_chunk_pages=None, buffer_pages=None,
                 min_chunk_pages=None):
        if io not in ("buffered", "direct") or policy not in ("superload", "fifo"):
            raise ValueError("expected buffered/direct I/O and superload/fifo policy")
        chunk_pages, buffer_count, short_pages, priority_burst, max_requests = (
            index(value) for value in (chunk_pages, buffer_count, short_pages, priority_burst, max_requests)
        )
        if min(chunk_pages, buffer_count, short_pages, priority_burst, max_requests) < 1:
            raise ValueError("scheduler limits must be positive")
        if min_chunk_pages is not None:
            min_chunk_pages = index(min_chunk_pages)
            if (policy != "superload" or not 1 <= min_chunk_pages <= chunk_pages
                    or first_chunk_pages is not None or tail_chunk_pages is not None):
                raise ValueError("progressive chunks require SuperLoad, a valid minimum and no first/tail sizes")
        first_chunk_pages = chunk_pages if first_chunk_pages is None else index(first_chunk_pages)
        tail_chunk_pages = chunk_pages if tail_chunk_pages is None else index(tail_chunk_pages)
        largest_chunk = max(chunk_pages, first_chunk_pages, tail_chunk_pages)
        buffer_pages = largest_chunk if buffer_pages is None else index(buffer_pages)
        if min(first_chunk_pages, tail_chunk_pages) < 1 or buffer_pages < largest_chunk:
            raise ValueError("chunk sizes must be positive and fit in each host buffer")
        if io == "direct" and (not hasattr(os, "O_DIRECT") or geometry.page_bytes % mmap.PAGESIZE):
            raise ValueError("Direct I/O requires Linux and aligned KV pages")
        self._path = path
        self._geometry = geometry
        self._device = device
        self._io = io
        self._policy = policy
        self._chunk_pages = chunk_pages
        self._first_chunk_pages = first_chunk_pages
        self._tail_chunk_pages = tail_chunk_pages
        self._min_chunk_pages = min_chunk_pages
        self._buffer_pages = buffer_pages
        self._host_cache_pages = index(host_cache_pages)
        if self._host_cache_pages < 0:
            raise ValueError("host_cache_pages must be nonnegative")
        self._read_workers = index(read_workers)
        if not 1 <= self._read_workers <= buffer_count:
            raise ValueError("read_workers must be between one and buffer_count")
        if self._read_workers > 1 and policy != "superload":
            raise ValueError("parallel reads require SuperLoad")
        self._buffer_count = buffer_count
        self._short_pages = short_pages
        self._priority_burst = priority_burst
        self._max_requests = max_requests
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
            host_cache = None
            if self._host_cache_pages:
                host_cache = HostPageCache(min(self._host_cache_pages, self._page_count), page_bytes)
                stack.callback(host_cache.close)
            sources = []
            for _ in range(self._buffer_count):
                buffer = HostBuffer(self._buffer_pages * page_bytes)
                stack.callback(buffer.close)
                source = LocalSource(fd, buffer, self._device, self._geometry, "page-first", self._page_count)
                source.host_cache = host_cache
                sources.append(source)
            self._reader = stack.enter_context(ThreadPoolExecutor(max_workers=self._read_workers))
            self._writer = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            self._upload_context = None
            if isinstance(self._device, Ascend):
                context = C.c_void_p()
                self._device.lib.aclrtGetCurrentContext.argtypes = [C.POINTER(C.c_void_p)]
                self._device.lib.aclrtSetCurrentContext.argtypes = [C.c_void_p]
                self._device.call("aclrtGetCurrentContext", C.byref(context))
                self._upload_context = context
            thread = Thread(target=self._run, args=(sources,), name="superload")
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

    def submit_scattered(self, pages, destinations) -> Future[ReloadResult]:
        """Copy each file page into its ordered sequence of (address, length) spans."""
        submitted_ns = perf_counter_ns()
        pages = tuple(index(page) for page in pages)
        destinations = tuple(tuple((index(address), index(size)) for address, size in spans)
                             for spans in destinations)
        if not pages or len(destinations) != len(pages):
            raise ValueError("expected a destination span list for each source page")
        regions = []
        for spans in destinations:
            if any(address <= 0 or size <= 0 for address, size in spans):
                raise ValueError("expected positive destination addresses and span lengths")
            if sum(size for _, size in spans) != self._geometry.page_bytes:
                raise ValueError("destination spans must cover exactly one page")
            regions.extend((address, address + size) for address, size in spans)
        regions.sort()
        if self._overlap(regions):
            raise ValueError("destination spans overlap")
        return self._submit(pages, destinations, tuple(regions), submitted_ns)

    def submit_spans(self, pages, spans) -> Future[ReloadResult]:
        """Copy ordered file pages to original allocation spans, including padding.

        Each (address, length) must describe one contiguous device allocation
        or a slice of one. Split only at read chunk and allocation boundaries.
        """
        submitted_ns = perf_counter_ns()
        pages = tuple(index(page) for page in pages)
        spans = tuple((index(address), index(size)) for address, size in spans)
        offsets, regions = [], []
        total = 0
        for address, size in spans:
            if address <= 0 or size <= 0:
                raise ValueError("expected positive destination addresses and span lengths")
            offsets.append(total)
            regions.append((address, address + size))
            total += size
        if not pages or total != len(pages) * self._geometry.page_bytes:
            raise ValueError("destination spans must exactly cover the requested pages")
        regions.sort()
        if self._overlap(regions):
            raise ValueError("destination spans overlap")
        layout = _SpanLayout(tuple(offsets), spans)
        return self._submit(pages, layout, tuple(regions), submitted_ns)

    @staticmethod
    def _overlap(regions):
        previous_end = 0
        for start, end in regions:
            if start < previous_end:
                return True
            previous_end = end
        return False

    def _submit(self, pages, destination, regions, submitted_ns):
        with self._lock:
            if self._thread is None or self._closed:
                raise RuntimeError("scheduler is not open")
            if min(pages) < 0 or max(pages) >= self._page_count:
                raise ValueError("page outside the KV file")
            if len(self._destinations) >= self._max_requests:
                raise BufferError("maximum outstanding reload requests reached")
            if any(self._overlap(merge(regions, occupied)) for occupied in self._destinations.values()):
                raise ValueError("destination overlaps an outstanding reload")
            future = Future()
            future.set_running_or_notify_cancel()
            request_id = self._next_id
            self._next_id += 1
            self._destinations[request_id] = regions
            self._events.put(_Request(request_id, pages, destination, submitted_ns, future))
            return future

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

    def _select(self, candidates, request_of, streak):
        first = candidates[0]
        if self._policy == "fifo":
            return first, 0
        short = next((candidate for candidate in candidates
                      if len(request_of(candidate).pages) <= self._short_pages), None)
        high = next((candidate for candidate in candidates
                     if len(request_of(candidate).pages) > self._short_pages), None)
        if short is not None and high is not None:
            if streak < self._priority_burst:
                return short, streak + 1
            return high, 0
        return first, 0

    def _enqueue(self, stage, chunk, executor, work, *args):
        future = executor.submit(work, *args)
        future.add_done_callback(lambda finished: self._events.put((stage, chunk, finished)))

    def _upload(self, chunk):
        if self._upload_context is not None:
            self._device.call("aclrtSetCurrentContext", self._upload_context)
            self._upload_context = None
        page_bytes = self._geometry.page_bytes
        destination = chunk.request.destination
        if isinstance(destination, int):
            amount = (chunk.end - chunk.begin) * page_bytes
            chunk.source.upload(destination + chunk.begin * page_bytes, amount)
        elif isinstance(destination, _SpanLayout):
            source = chunk.source.stager.address
            for address, size in destination.window(chunk.begin * page_bytes, chunk.end * page_bytes):
                self._device.upload(address, source, size)
                source += size
        else:
            source = chunk.source.stager.address
            for spans in destination[chunk.begin:chunk.end]:
                for address, size in spans:
                    self._device.upload(address, source, size)
                    source += size
        return perf_counter_ns()

    def _finish(self, chunk, result, reading, free, staged):
        request = chunk.request
        try:
            value = result.result()
        except BaseException as error:
            if request.error is None:
                request.error = error
        else:
            if reading:
                request.storage_bytes += value["storage_bytes"]
                request.cached_pages += value.get("cached_pages", 0)
            if reading and request.error is None:
                staged.append(chunk)
                return
            if not reading:
                request.copied += chunk.end - chunk.begin
                request.ready_ns = value
        request.inflight -= 1
        free.append(chunk.source)

    def _retire(self, pending, staged, free):
        for chunk in staged[:]:
            if chunk.request.error is not None:
                staged.remove(chunk)
                chunk.request.inflight -= 1
                free.append(chunk.source)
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
                request.future.set_result(ReloadResult(request.request_id, pages, pages * self._geometry.page_bytes,
                                                       request.submitted_ns, request.ready_ns,
                                                       request.storage_bytes, request.cached_pages))

    def _run(self, sources):
        free = deque(sources)
        pending = {}
        staged = []
        closing = writing = False
        reading = 0
        read_streak = copy_streak = 0
        short_completed = False
        high_chunk_pages = self._chunk_pages
        quiet_reads = 0
        short_arrived = False
        while not closing or pending:
            event = self._events.get()
            if event is None:
                closing = True
            elif isinstance(event, _Request):
                if not pending:
                    short_completed = False
                    high_chunk_pages = self._chunk_pages
                    quiet_reads = 0
                    short_arrived = False
                pending[event.request_id] = event
                if self._min_chunk_pages is not None and len(event.pages) <= self._short_pages:
                    high_chunk_pages = max(self._min_chunk_pages, high_chunk_pages // 2)
                    quiet_reads = 0
                    short_arrived = True
            else:
                stage, chunk, result = event
                if stage == "read":
                    reading -= 1
                else:
                    writing = False
                self._finish(chunk, result, stage == "read", free, staged)
                request = chunk.request
                if (self._min_chunk_pages is not None and stage == "read"
                        and request.error is None and len(request.pages) > self._short_pages):
                    if short_arrived:
                        short_arrived = False
                    elif high_chunk_pages < self._chunk_pages:
                        quiet_reads += 1
                        if quiet_reads == 2:
                            high_chunk_pages = self._chunk_pages
                if (self._min_chunk_pages is None and stage == "copy" and request.error is None
                        and len(request.pages) <= self._short_pages
                        and request.copied == len(request.pages)):
                    short_completed = True
                self._retire(pending, staged, free)

            if staged and not writing:
                chunk, copy_streak = self._select(staged, lambda item: item.request, copy_streak)
                staged.remove(chunk)
                self._enqueue("copy", chunk, self._writer, self._upload, chunk)
                writing = True

            # A reader owns its slot until the matching upload or failure.
            # Finish in any order, but never retire a request with live chunks.
            while pending and free and reading < self._read_workers:
                candidates = list(pending.values())
                if self._policy == "fifo":
                    candidates = candidates[:1]
                eligible = [request for request in candidates if request.error is None
                            and request.sent < len(request.pages)]
                if eligible:
                    request, read_streak = self._select(eligible, lambda item: item, read_streak)
                    begin = request.sent
                    pages = self._chunk_pages
                    if len(request.pages) > self._short_pages:
                        if self._min_chunk_pages is not None:
                            pages = high_chunk_pages
                        elif begin == 0:
                            pages = self._first_chunk_pages
                        elif short_completed and not any(
                            len(other.pages) <= self._short_pages for other in pending.values()
                        ):
                            pages = self._tail_chunk_pages
                    end = min(begin + pages, len(request.pages))
                    chunk = _Chunk(request, free.popleft(), begin, end)
                    request.sent = end
                    request.inflight += 1
                    self._enqueue("read", chunk, self._reader, chunk.source.read, request.pages[begin:end])
                    reading += 1
                else:
                    break
