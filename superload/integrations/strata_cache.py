"""Strata's cache-aware batch selection and bounded SSD-to-host prefetch."""

import mmap
import os
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import groupby, islice
from operator import index
from pathlib import Path
from time import monotonic, perf_counter_ns

from ..dataset.corpus import Extent, read_spans
from .bidaw import SharedPages


@dataclass(frozen=True)
class Prefill:
    request_id: str
    load: frozenset
    compute: int


def form_batch(queue, capacity, *, load_ratio=100, tokens_per_page=128, token_budget=None):
    """Apply Strata Algorithm 1 to the eligible requests, in queue order."""
    if capacity <= 0 or not queue:
        return []
    waiting = list(queue)
    selected = []
    deferred = []
    loading = set()
    compute = 0

    def add(request):
        nonlocal compute
        selected.append(request)
        loading.update(request.load)
        compute += request.compute

    def fits(request):
        return token_budget is None or compute + request.compute <= token_budget

    def add_shared(request):
        add(request)
        for other in tuple(waiting):
            if len(selected) == capacity:
                break
            if fits(other) and other.load and other.load <= loading:
                waiting.remove(other)
                add(other)

    add_shared(waiting.pop(0))
    while waiting and len(selected) < capacity:
        request = waiting.pop(0)
        if not fits(request):
            continue
        if len(loading | request.load) * tokens_per_page > load_ratio * (compute + request.compute):
            deferred.append(request)
        else:
            add_shared(request)
    for request in deferred:
        if len(selected) == capacity:
            break
        if fits(request):
            add(request)
    return selected


class TransientPrefixes:
    """Track shared prefixes whose reusable pages are still queued or computing."""

    def __init__(self, block_size, threshold):
        self.block_size = block_size
        self.threshold = threshold
        self._pending = set()

    def _missing(self, keys, ready_tokens):
        first = (ready_tokens + self.threshold) // self.block_size
        return keys[first:]

    def mark(self, keys, ready_tokens):
        self._pending.update(self._missing(keys, ready_tokens))

    def should_defer(self, keys, ready_tokens):
        return not self._pending.isdisjoint(self._missing(keys, ready_tokens))


@dataclass(frozen=True)
class FilePage:
    key: object
    path: Path | None
    page: int


@dataclass(frozen=True)
class HostTransfer:
    path: str
    slots: tuple[int, ...]
    counters: dict[str, int]
    submitted_ns: int


@dataclass
class Prefetch:
    pages: tuple[FilePage, ...]
    started: float
    submitted_ns: int
    counters: Counter
    fetched: set


class StrataHost:
    """A page-first, LRU host tier with asynchronous storage readers.

    Only the engine's scheduling thread mutates the directory. Readers write
    reserved slots, and selected slots remain leased until their transfer ends.
    """

    def __init__(self, page_bytes, capacity, io, *, read_pages=8, read_workers=1, read_inflight_pages=None):
        read_workers = index(read_workers)
        read_inflight_pages = capacity if read_inflight_pages is None else index(read_inflight_pages)
        if min(page_bytes, capacity, read_pages, read_workers, read_inflight_pages) < 1:
            raise ValueError("Strata requires positive page, host tier, prefetch and read worker limits")
        if io not in ("direct", "buffered"):
            raise ValueError("Strata requires Direct I/O or Buffered I/O")
        if io == "direct" and (not hasattr(os, "O_DIRECT") or page_bytes % mmap.PAGESIZE):
            raise ValueError("Strata Direct I/O requires Linux and page-aligned KV")
        self.page_bytes = page_bytes
        self.capacity = capacity
        self._flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | (os.O_DIRECT if io == "direct" else 0)
        self._memory = SharedPages(page_bytes * capacity)
        self._reader = ThreadPoolExecutor(max_workers=read_workers, thread_name_prefix="strata-ssd")
        self._read_workers = read_workers
        self._read_inflight_pages = min(capacity, read_inflight_pages)
        self._read_pages = min(capacity, read_pages)
        self._free = set(range(capacity))
        self._resident = OrderedDict()
        self._pending = OrderedDict()
        self._leases = {}
        self._protected = Counter()
        self._reading = {}
        self._reading_keys = set()
        self._errors = {}

    @property
    def referenced_paths(self):
        paths = {page.path for job in self._pending.values() for page in job.pages}
        paths.update(page.path for _, _, pages, _ in self._reading.values() for page in pages)
        return paths - {None}

    def resident(self, key):
        return key in self._resident

    def prepare(self, request_id, pages):
        pages = tuple(pages)[:self.capacity]
        current = self._pending.get(request_id)
        if current is None or current.pages != pages:
            self.cancel(request_id)
            self._pending[request_id] = Prefetch(pages, monotonic(), perf_counter_ns(), Counter(), set())
        return pages

    def ready(self, request_id):
        job = self._pending.get(request_id)
        if job is None:
            return ()
        count = 0
        for page in job.pages:
            if page.key not in self._resident:
                break
            count += 1
        return job.pages[:count]

    def select(self, request_id, *, policy, timeout=0.1):
        """Select the available prefix, or None while the configured policy waits."""
        self.poll()
        job = self._pending.get(request_id)
        if job is None:
            return ()
        error = self._errors.get(request_id)
        if error is not None:
            raise error
        ready = self.ready(request_id)
        if len(ready) == len(job.pages) or policy == "best_effort":
            return ready
        if policy == "timeout" and monotonic() - job.started >= timeout:
            return ready
        return None

    def claim(self, request_id, pages):
        job = self._pending.pop(request_id)
        keys = tuple(page.key for page in pages)
        slots = tuple(self._resident[key] for key in keys)
        for key in keys:
            self._resident.move_to_end(key)
        self._protected.update(keys)
        self._leases[request_id] = keys
        counters = dict(job.counters)
        counters["fetched_pages"] = len(job.fetched.intersection(keys))
        return HostTransfer(self._memory.path, slots, counters, job.submitted_ns)

    def cancel(self, request_id):
        self._pending.pop(request_id, None)
        self._errors.pop(request_id, None)

    def release(self, request_id):
        self._protected.subtract(self._leases.pop(request_id, ()))
        self._protected = +self._protected

    def reserve_backup(self, keys, *, pool_only=False):
        # Keep prefetched pages available until their waiting request is admitted.
        wanted = self._reading_keys | {page.key for job in self._pending.values() for page in job.pages}
        unavailable = self._protected.keys() | wanted | set(keys)
        victims = iter([key for key in self._resident if key not in unavailable])
        slots = []
        hits = []
        for key in keys:
            if pool_only:
                hit = key in self._resident
                hits.append(hit)
                if hit:
                    self._protected[key] += 1
                    slots.append(self._resident[key])
                    continue
            if key in self._resident or key in wanted:
                slots.append(-1)
                continue
            if not self._free:
                victim = next(victims, None)
                if victim is None:
                    slots.append(-1)
                    continue
                self._free.add(self._resident.pop(victim))
            slots.append(self._free.pop())
        return self._memory.path, tuple(slots), tuple(hits)

    def finish_backup(self, keys, slots, success, *, hits=()):
        for key, slot, hit in zip(keys, slots, hits or (False,) * len(slots), strict=True):
            if hit:
                self._protected[key] -= 1
                if not self._protected[key]:
                    del self._protected[key]
                continue
            if slot < 0:
                continue
            if success and key not in self._resident:
                self._resident[key] = slot
            else:
                self._free.add(slot)

    def poll(self):
        for future, (request_id, job, pages, slots) in tuple(self._reading.items()):
            if not future.done():
                continue
            del self._reading[future]
            self._reading_keys.difference_update(page.key for page in pages)
            try:
                calls, elapsed = future.result()
            except Exception as error:
                self._free.update(slots)
                if self._pending.get(request_id) is job:
                    self._errors[request_id] = error
                continue
            job.counters.update(read_calls=calls, disk_ns=elapsed)
            job.fetched.update(page.key for page in pages)
            wanted = None
            if self._pending.get(request_id) is not job:
                # A running pread cannot be interrupted safely. A cancelled
                # prefetch may still serve requests that are waiting for it.
                wanted = {page.key for pending in self._pending.values() for page in pending.pages}
            for page, slot in zip(pages, slots):
                if page.key in self._resident or (wanted is not None and page.key not in wanted):
                    self._free.add(slot)
                else:
                    self._resident[page.key] = slot

    def dispatch(self):
        self.poll()
        if len(self._reading) == self._read_workers:
            return
        protected = set(self._protected)
        for request_id, job in self._pending.items():
            if request_id in self._errors:
                continue
            missing = {page.key: page for page in job.pages if page.key not in self._resident
                       and page.key not in self._reading_keys and page.path is not None}
            # Keep this request's leading pages resident until it can be admitted.
            protected.update(page.key for page in job.pages)
            if not missing:
                continue
            victims = [key for key in self._resident if key not in protected]
            remaining = iter(missing.values())
            count = len(missing)
            while count and len(self._reading) < self._read_workers:
                batch = min(count, self._read_pages, len(self._free) + len(victims),
                            self._read_inflight_pages - len(self._reading_keys))
                if not batch:
                    return
                evict = max(0, batch - len(self._free))
                for victim in victims[:evict]:
                    self._free.add(self._resident.pop(victim))
                del victims[:evict]
                pages = sorted(islice(remaining, batch), key=lambda page: (page.path, page.page))
                slots = tuple(sorted(self._free)[:batch])
                self._free.difference_update(slots)
                future = self._reader.submit(self._read, pages, slots)
                self._reading[future] = request_id, job, pages, slots
                self._reading_keys.update(page.key for page in pages)
                count -= batch
            if len(self._reading) == self._read_workers:
                return

    def _read(self, pages, slots):
        started = perf_counter_ns()
        calls = 0
        size = self.page_bytes
        with memoryview(self._memory.mapping) as buffer:
            for path, group in groupby(zip(pages, slots), key=lambda pair: pair[0].path):
                spans = []
                for page, slot in group:
                    offset, target = page.page * size, slot * size
                    previous = spans[-1] if spans else None
                    if previous and (previous.offset + previous.size, previous.target + previous.size) == (offset, target):
                        spans[-1] = Extent(previous.offset, previous.target, previous.size + size)
                    else:
                        spans.append(Extent(offset, target, size))
                fd = os.open(path, self._flags)
                try:
                    calls += read_spans(fd, buffer, spans)[0]
                finally:
                    os.close(fd)
        return calls, perf_counter_ns() - started

    def close(self):
        self._reader.shutdown(wait=True, cancel_futures=True)
        self._memory.close()
