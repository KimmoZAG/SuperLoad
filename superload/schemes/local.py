"""Read KV ranges into aligned DRAM and transfer them to HBM."""

import time
from collections import Counter

from ..dataset.corpus import Extent, make_plan, read_spans


class LocalSource:
    def __init__(self, fd, stager, device, spec, layout, page_count):
        self.fd = fd
        self.stager = stager
        self.device = device
        self.spec = spec
        self.layout = layout
        self.page_count = page_count
        self.host_cache = None

    def read(self, pages):
        if self.host_cache is not None:
            return self.host_cache.read(self, pages)
        start = time.perf_counter_ns()
        spans = make_plan(self.layout, self.spec, pages, self.page_count)
        read_start = time.perf_counter_ns()
        calls, amount = read_spans(self.fd, self.stager.view, spans)
        return Counter(storage_bytes=amount, read_calls=calls,
                       disk_ns=time.perf_counter_ns() - read_start, staging_ns=read_start - start)

    def upload(self, address, amount):
        start = time.perf_counter_ns()
        self.device.upload(address, self.stager.address, amount)
        return Counter(hbm_bytes=amount, h2d_ns=time.perf_counter_ns() - start)

    def read_mixed(self, pages, sizes, stripe_fd, raw_pages):
        """Pack only the requested bytes while keeping adjacent file reads merged."""
        start = time.perf_counter_ns()
        plans = {self.fd: [], stripe_fd: []}
        hits = []
        packed = 0
        for page, size in zip(pages, sizes, strict=True):
            whole = size == self.spec.page_bytes
            if whole and page in raw_pages:
                hits.append((packed, raw_pages[page]))
                packed += size
                continue
            plan = plans[self.fd if whole else stripe_fd]
            offset = page * size
            if plan and plan[-1].offset + plan[-1].size == offset and plan[-1].target + plan[-1].size == packed:
                previous = plan[-1]
                plan[-1] = Extent(previous.offset, previous.target, previous.size + size)
            else:
                plan.append(Extent(offset, packed, size))
            packed += size
        read_start = time.perf_counter_ns()
        counts = Counter()
        for fd, plan in plans.items():
            calls, amount = read_spans(fd, self.stager.view, plan)
            counts.update(storage_bytes=amount, read_calls=calls)
        cache_start = time.perf_counter_ns()
        for target, payload in hits:
            self.stager.view[target:target + len(payload)] = payload
        counts.update(disk_ns=cache_start - read_start, staging_ns=read_start - start,
                      cached_pages=len(hits), host_cache_ns=time.perf_counter_ns() - cache_start if hits else 0)
        return counts

    def load(self, pages, address):
        counts = self.read(pages)
        counts.update(self.upload(address, len(pages) * self.spec.page_bytes))
        return counts
