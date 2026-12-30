"""Bidaw host preparation and device transfer for the vLLM connector."""

import ctypes as C
import mmap
import os
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory, mkstemp
from time import perf_counter_ns, time
from uuid import uuid4

from ..dataset.corpus import Extent, read_spans
from ..hardware.device import Ascend
from ..runtime import ReloadResult
from ..schemes.bidaw import ReusePredictor, disk_priority, ghost_hits
from .prefix_store import page_keys


class SharedPages:
    """A bounded host-memory pool, mmap'ed by the scheduler and the worker."""

    def __init__(self, size, path=None):
        self._temporary = None
        if path is not None:
            self._fd = os.open(path, os.O_RDWR)
        elif hasattr(os, "memfd_create"):
            self._fd = os.memfd_create("superload-bidaw")
            path = f"/proc/{os.getpid()}/fd/{self._fd}"
        else:
            self._fd, path = mkstemp(prefix="superload-bidaw-")
            self._temporary = Path(path)
        self.path = path
        try:
            if size is not None:
                os.ftruncate(self._fd, size)
            self.mapping = mmap.mmap(self._fd, 0)
        except BaseException:
            os.close(self._fd)
            if self._temporary is not None:
                self._temporary.unlink(missing_ok=True)
            raise
        self.address = C.addressof(C.c_ubyte.from_buffer(self.mapping))

    def close(self):
        self.mapping.close()
        os.close(self._fd)
        if self._temporary is not None:
            self._temporary.unlink(missing_ok=True)


@dataclass
class Preparation:
    request_id: str
    session: str
    arrival: float
    submitted_ns: int
    path: Path
    first_page: int
    block_start: int
    keys: tuple[bytes, ...]
    slots: list[int]
    misses: tuple[int, ...]
    file_pages: tuple[int, ...] | None = None
    staging: tuple[int, ...] = ()
    future: Future | None = None
    disk_start_ns: int = 0
    ready_ns: int = 0
    read_calls: int = 0
    disk_ns: int = 0
    cancelled: bool = False
    sent: bool = False
    protected: bool = False
    error: Exception | None = None


@dataclass(frozen=True)
class PreparedKV:
    path: str
    slots: tuple[int, ...]
    submitted_ns: int
    ready_ns: int
    disk_pages: int
    read_calls: int
    disk_ns: int


@dataclass(frozen=True)
class SaveKV:
    request_id: str
    path: Path
    shared_path: str
    block_ids: tuple[int, ...]
    slots: tuple[int, ...]


class BidawHost:
    """Prepare SSD misses before vLLM allocates device blocks."""

    def __init__(self, page_bytes, cache_pages, staging_pages, io, *, live_root=None, read_workers=1,
                 host_pool_pages=0):
        read_workers = index(read_workers)
        if min(page_bytes, staging_pages, read_workers) < 1 or cache_pages < 0:
            raise ValueError("Bidaw requires positive page size, staging capacity and read worker count")
        if io not in ("direct", "buffered"):
            raise ValueError("Bidaw requires Direct I/O or Buffered I/O")
        if io == "direct" and (not hasattr(os, "O_DIRECT") or page_bytes % mmap.PAGESIZE):
            raise ValueError("Bidaw Direct I/O requires Linux and aligned KV pages")
        self.page_bytes = page_bytes
        self._shared_pool = bool(host_pool_pages)
        if self._shared_pool and host_pool_pages < staging_pages:
            raise ValueError("Bidaw host pool must fit the SSD read budget")
        self._capacity = host_pool_pages or cache_pages
        self._flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | (os.O_DIRECT if io == "direct" else 0)
        self._memory = SharedPages((host_pool_pages or cache_pages + staging_pages) * page_bytes)
        self._free_cache = set(range(self._capacity))
        self._free_staging = (self._free_cache if self._shared_pool
                              else set(range(cache_pages, cache_pages + staging_pages)))
        self._staging_capacity = staging_pages
        self._resident = {}
        self._protected = Counter()
        self._requests = {}
        self._preparing = {}
        self._reading = {}
        self._read_workers = read_workers
        self._reader = ThreadPoolExecutor(max_workers=read_workers, thread_name_prefix="bidaw-ssd")
        self._ghost = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bidaw-ghost")
        self._fit = None
        self.predictor = ReusePredictor(self._capacity)
        self.evictions = 0
        self._live = None
        if live_root is not None:
            Path(live_root).mkdir(parents=True, exist_ok=True)
            self._live = TemporaryDirectory(prefix="bidaw-", dir=live_root)
        self._versions = {}
        self._saving = {}
        self._saving_sessions = Counter()
        self._obsolete = set()

    def get(self, request_id):
        return self._requests.get(request_id)

    def prepare(self, request_id, session, arrival, path, first_page, keys, *, block_start=0, file_pages=None):
        resident = self._resident.get(session, {})
        slots = [resident.get(key, -1) for key in keys]
        misses = tuple(i for i, slot in enumerate(slots) if slot < 0)
        if len(misses) > self._staging_capacity or (self._shared_pool and len(keys) > self._capacity):
            raise ValueError("Bidaw staging cannot hold the request's SSD misses")
        now = perf_counter_ns()
        if file_pages is not None and len(file_pages) != len(keys):
            raise ValueError("Bidaw requires one file page per requested KV key")
        job = Preparation(request_id, session, arrival, now, path, first_page, block_start, keys, slots,
                          misses, file_pages)
        self._requests[request_id] = job
        if not self._shared_pool or not misses:
            self._protect(job)
        self.predictor.observe(session, block_start + len(keys))
        if misses:
            self._preparing[request_id] = job
        else:
            job.ready_ns = now
        return job

    def _protect(self, job):
        self._protected[job.session] += 1
        job.protected = True

    def poll(self):
        for request_id, job in tuple(self._reading.items()):
            if not job.future.done():
                continue
            del self._reading[request_id]
            try:
                job.read_calls, job.disk_ns = job.future.result()
            except Exception as exc:
                job.error = exc
            job.ready_ns = perf_counter_ns()
            if job.cancelled:
                self.release(job.request_id, retain=False)

        if self._fit is not None and self._fit.done():
            self.predictor.fitted(self._fit.result())
            self._fit = None
        if self._capacity and self._fit is None:
            window = self.predictor.training_window()
            if window:
                self._fit = self._ghost.submit(ghost_hits, window, self._capacity, self.predictor.bucket)

    def dispatch(self, now=None):
        now = time() if now is None else now
        while self._preparing and len(self._reading) < self._read_workers:
            job = max(self._preparing.values(), key=lambda item: (
                *disk_priority(max(0, now - item.arrival), len(item.misses)), -item.arrival))
            if self._shared_pool:
                # Queued requests take no lease. Recheck their hits before reserving space.
                resident = self._resident.get(job.session, {})
                job.slots = [resident.get(key, -1) for key in job.keys]
                job.misses = tuple(i for i, slot in enumerate(job.slots) if slot < 0)
                needed = len(job.misses)
                if not needed or needed > self._staging_capacity:
                    del self._preparing[job.request_id]
                    job.ready_ns = perf_counter_ns()
                    if needed:
                        job.error = ValueError("Bidaw SSD misses exceed the read budget")
                    else:
                        self._protect(job)
                    continue
                if needed + sum(len(work.misses) for work in self._reading.values()) > self._staging_capacity:
                    return
                self._make_room(job.session, needed)
                if needed > len(self._free_staging) and not self._protected[job.session]:
                    for key in resident.keys() - set(job.keys):
                        self._free_cache.add(resident.pop(key))
                        if needed == len(self._free_staging):
                            break
            if len(job.misses) > len(self._free_staging):
                return
            if self._shared_pool:
                self._protect(job)
            del self._preparing[job.request_id]
            job.staging = tuple(sorted(self._free_staging)[:len(job.misses)])
            self._free_staging.difference_update(job.staging)
            for index, slot in zip(job.misses, job.staging):
                job.slots[index] = slot
            job.disk_start_ns = perf_counter_ns()
            job.future = self._reader.submit(self._prefetch, job)
            self._reading[job.request_id] = job

    def _prefetch(self, job):
        start = perf_counter_ns()
        size = self.page_bytes
        spans = []
        for index, slot in zip(job.misses, job.staging):
            page = job.first_page + index if job.file_pages is None else job.file_pages[index]
            offset, target = page * size, slot * size
            previous = spans[-1] if spans else None
            if previous and (previous.offset + previous.size, previous.target + previous.size) == (offset, target):
                spans[-1] = Extent(previous.offset, previous.target, previous.size + size)
            else:
                spans.append(Extent(offset, target, size))
        fd = os.open(job.path, self._flags)
        try:
            with memoryview(self._memory.mapping) as target:
                calls, _ = read_spans(fd, target, spans)
        finally:
            os.close(fd)
        return calls, perf_counter_ns() - start

    def transfer(self, job):
        if not job.ready_ns or job.error is not None or job.cancelled:
            raise RuntimeError("Bidaw transfer requires a prepared request")
        job.sent = True
        return PreparedKV(self._memory.path, tuple(job.slots), job.submitted_ns, job.ready_ns,
                          len(job.misses), job.read_calls, job.disk_ns)

    def _evict(self, session):
        self._free_cache.update(self._resident.pop(session).values())

    def _make_room(self, session, missing):
        if missing <= len(self._free_cache):
            return
        victims = sorted((other for other in self._resident if other != session and not self._protected[other]),
                         key=self.predictor.potential)
        for other in victims:
            self._evict(other)
            self.evictions += 1
            if missing <= len(self._free_cache):
                break

    def _retain(self, job):
        session = job.session
        if not self._capacity or self._protected[session]:
            return
        resident = self._resident.setdefault(session, {})
        keys = job.keys[:self._capacity]
        # Keep a longer prefix when this request only accesses a shorter one.
        if tuple(resident)[:len(keys)] == keys:
            return
        for key in resident.keys() - set(keys):
            self._free_cache.add(resident.pop(key))
        if self._shared_pool:
            retained = set()
            for key, source in zip(keys, job.slots):
                if key not in resident:
                    resident[key] = source
                    retained.add(source)
            job.staging = tuple(slot for slot in job.staging if slot not in retained)
            return
        missing = sum(key not in resident for key in keys)
        self._make_room(session, missing)
        retained = set()
        for key, source in zip(keys, job.slots):
            if key not in resident and self._free_cache:
                self._free_staging.add(self._free_cache.pop())
                resident[key] = source
                retained.add(source)
        # Reassign the shared slots instead of copying pages on the scheduler thread.
        job.staging = tuple(slot for slot in job.staging if slot not in retained)
        if not resident:
            del self._resident[session]

    def release(self, request_id, *, retain=True):
        job = self._requests.get(request_id)
        if job is None:
            return
        if request_id in self._reading:
            job.cancelled = True
            return
        del self._requests[request_id]
        self._preparing.pop(request_id, None)
        if job.protected:
            self._protected[job.session] -= 1
        if retain and job.ready_ns and job.error is None:
            self._retain(job)
        if not self._protected[job.session]:
            self._protected.pop(job.session, None)
        self._free_staging.update(job.staging)
        self._remove_obsolete(job.path)

    def saving(self, session):
        return bool(self._saving_sessions[session])

    def version(self, session):
        version = self._versions.get(session)
        return version[1:] if version is not None else (None, ())

    def begin_save(self, request_id, session, arrival, keys, block_ids):
        if self._live is None:
            raise RuntimeError("Bidaw writeback requires a live store")
        target = Path(self._live.name) / (uuid4().hex + ".bin")
        reserved = {}
        if self._capacity and not self._protected[session]:
            wanted = keys[:self._capacity]
            resident = self._resident.get(session, {})
            for key in resident.keys() - set(wanted):
                self._free_cache.add(resident.pop(key))
            missing = [key for key in wanted if key not in resident]
            self._make_room(session, len(missing))
            for key in missing[:len(self._free_cache)]:
                reserved[key] = self._free_cache.pop()
        self._protected[session] += 1
        self._saving_sessions[session] += 1
        self._saving[request_id] = (session, arrival, target, keys, reserved)
        return SaveKV(request_id, target, self._memory.path, block_ids,
                      tuple(reserved.get(key, -1) for key in keys))

    def finish_save(self, request_id):
        session, arrival, target, keys, reserved = self._saving.pop(request_id)
        self._protected[session] -= 1
        self._saving_sessions[session] -= 1
        if not self._protected[session]:
            del self._protected[session]
        if not self._saving_sessions[session]:
            del self._saving_sessions[session]
        previous = self._versions.get(session)
        if target.is_file() and (previous is None or previous[0] <= arrival):
            self._versions[session] = (arrival, target, keys)
            if reserved:
                self._resident.setdefault(session, {}).update(reserved)
            if previous is not None:
                self._obsolete.add(previous[1])
                self._remove_obsolete(previous[1])
        else:
            target.unlink(missing_ok=True)
            self._free_cache.update(reserved.values())

    def _remove_obsolete(self, path):
        if path in self._obsolete and all(job.path != path for job in self._requests.values()):
            path.unlink(missing_ok=True)
            self._obsolete.remove(path)

    def close(self):
        self._reader.shutdown(wait=True, cancel_futures=True)
        self._ghost.shutdown(wait=True, cancel_futures=True)
        self._memory.close()
        if self._live is not None:
            self._live.cleanup()


class BidawDevice:
    """Copy already-prepared host pages to the separately allocated device blocks."""

    def __init__(self, device, page_bytes, *, pinned=False):
        self._device = device
        self._page_bytes = page_bytes
        self._upload_memory = None
        self._save_memory = None
        self._context = None
        if isinstance(device, Ascend):
            self._context = C.c_void_p()
            device.lib.aclrtGetCurrentContext.argtypes = [C.POINTER(C.c_void_p)]
            device.lib.aclrtSetCurrentContext.argtypes = [C.c_void_p]
            device.call("aclrtGetCurrentContext", C.byref(self._context))
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bidaw-h2d",
                                            initializer=self._bind)
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bidaw-save", initializer=self._bind)
        self._pinned_context = device.allocate_host(page_bytes) if pinned else None
        self._pinned = self._pinned_context.__enter__() if pinned else None

    def _bind(self):
        if self._context is not None:
            self._device.call("aclrtSetCurrentContext", self._context)

    def submit(self, prepared, destinations):
        return self._executor.submit(self._copy, prepared, destinations)

    def _copy(self, prepared, destinations):
        if self._upload_memory is None:
            self._upload_memory = SharedPages(None, prepared.path)
        start = perf_counter_ns()
        for slot, spans in zip(prepared.slots, destinations, strict=True):
            address = self._upload_memory.address + slot * self._page_bytes
            if self._pinned is not None:
                C.memmove(self._pinned.address, address, self._page_bytes)
                address = self._pinned.address
            for destination, size in spans:
                self._device.upload(destination, address, size)
                address += size
        done = perf_counter_ns()
        pages = len(prepared.slots)
        return ReloadResult(-1, pages, pages * self._page_bytes, prepared.submitted_ns, done,
                            storage_bytes=prepared.disk_pages * self._page_bytes,
                            cached_pages=pages - prepared.disk_pages, read_calls=prepared.read_calls,
                            disk_ns=prepared.disk_ns, upload_ns=done - start)

    def verify(self, prepared, actual, plane_sizes):
        with memoryview(self._upload_memory.mapping) as data:
            for slot in prepared.slots:
                offset = slot * self._page_bytes
                for size in plane_sizes:
                    if next(actual) != data[offset:offset + size]:
                        raise ValueError("device KV differs from the prepared Bidaw host page")
                    offset += size

    def save(self, transfer, sources):
        return self._writer.submit(self._save, transfer, sources)

    def _save(self, transfer, sources):
        if self._save_memory is None:
            self._save_memory = SharedPages(None, transfer.shared_path)
        temporary = transfer.path.with_suffix(".tmp")
        try:
            with temporary.open("xb") as out, memoryview(self._save_memory.mapping) as data:
                for slot, spans in zip(transfer.slots, sources, strict=True):
                    offset = slot * self._page_bytes
                    for source, size in spans:
                        contents = self._device.download(source, size)
                        out.write(contents)
                        if slot >= 0:
                            data[offset:offset + size] = contents
                        offset += size
                out.flush()
                os.fsync(out.fileno())
            temporary.replace(transfer.path)
        finally:
            temporary.unlink(missing_ok=True)

    def close(self):
        self._executor.shutdown(wait=True)
        self._writer.shutdown(wait=True)
        for memory in (self._upload_memory, self._save_memory):
            if memory is not None:
                memory.close()
        if self._pinned_context is not None:
            self._pinned_context.__exit__(None, None, None)
