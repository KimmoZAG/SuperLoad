"""Bounded read-through cache for a single immutable, page-first file."""

from collections import Counter, OrderedDict
from threading import Lock
from time import perf_counter_ns

from ..dataset.corpus import Extent, read_spans
from ..hardware.device import HostBuffer


class HostPageCache:
    def __init__(self, capacity, page_bytes):
        self._capacity = capacity
        self._size = page_bytes
        self._buffer = HostBuffer(capacity * page_bytes)
        self._slots = OrderedDict()
        self._lock = Lock()

    def close(self):
        self._buffer.close()

    def _slot(self, index):
        return self._buffer.view[index * self._size:(index+1) * self._size]

    def prime(self, fd, pages, page_count):
        for index, page in enumerate(pages):
            if page >= page_count:
                raise ValueError("cache page outside the KV file")
            with self._slot(index) as slot:
                read_spans(fd, slot, (Extent(page * self._size, 0, self._size),))
            self._slots[page] = index

    def read(self, source, pages):
        """Copy hits before releasing the lock. Keep storage I/O outside it."""
        start = perf_counter_ns()
        size = self._size
        target = source.stager.view
        misses = []
        spans = []
        with self._lock:
            for i, page in enumerate(pages):
                pos = i * size
                if page in self._slots:
                    target[pos:pos+size] = self._slot(self._slots[page])
                    self._slots.move_to_end(page)
                    continue
                misses.append((page, pos))
                if spans and spans[-1].offset + spans[-1].size == page*size and (
                        spans[-1].target + spans[-1].size == pos):
                    last = spans[-1]
                    spans[-1] = Extent(last.offset, last.target, last.size + size)
                else:
                    spans.append(Extent(page*size, pos, size))
        before_io = perf_counter_ns()
        calls, amount = read_spans(source.fd, target, spans)
        disk_ns = perf_counter_ns() - before_io
        # Publish pages only after every span has been read successfully.
        # Concurrent fills for the same immutable page may finish first.
        if misses:
            with self._lock:
                for page, pos in misses:
                    if page in self._slots:
                        self._slots.move_to_end(page)
                        continue
                    if len(self._slots) == self._capacity:
                        _, index = self._slots.popitem(last=False)
                    else:
                        index = len(self._slots)
                    self._slot(index)[:] = target[pos:pos+size]
                    self._slots[page] = index
        return Counter(storage_bytes=amount, read_calls=calls, disk_ns=disk_ns,
                       cached_pages=len(pages)-len(misses),
                       host_cache_ns=perf_counter_ns() - start - disk_ns)
