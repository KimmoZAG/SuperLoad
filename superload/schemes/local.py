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
        self.mapped_address = None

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

    def read_mixed(self, pages, sizes, stripe_fd, raw_pages, nz_page=None, prefixes=None):
        """Pack only the requested bytes while keeping adjacent file reads merged."""
        if self.host_cache is not None:
            return self.host_cache.read(self, pages)
        start = time.perf_counter_ns()
        plans = {self.fd: [], stripe_fd: []}
        hits = []
        shared = []
        packed = 0
        for position, (page, size) in enumerate(zip(pages, sizes, strict=True)):
            whole = size == self.spec.page_bytes
            if page in raw_pages and (whole or nz_page is not None):
                hits.append((packed, raw_pages[page], whole))
                packed += size
                continue
            source_size, target = size, packed
            prefix = prefixes.get(position) if prefixes else None
            if prefix is not None:
                source_size = nz_page.suffix_bytes
                target += nz_page.prefix_bytes
                shared.append((packed, target, prefix))
            plan = plans[self.fd if whole and prefix is None else stripe_fd]
            offset = page * source_size
            if plan and plan[-1].offset + plan[-1].size == offset and plan[-1].target + plan[-1].size == target:
                previous = plan[-1]
                plan[-1] = Extent(previous.offset, previous.target, previous.size + source_size)
            else:
                plan.append(Extent(offset, target, source_size))
            packed += size
        read_start = time.perf_counter_ns()
        counts = Counter()
        for fd, plan in plans.items():
            calls, amount = read_spans(fd, self.stager.view, plan)
            counts.update(storage_bytes=amount, read_calls=calls)
        cache_start = time.perf_counter_ns()
        whole_hits = host_suffix_bytes = 0
        for target, payload, whole in hits:
            if whole:
                whole_hits += 1
            else:
                payload = nz_page.pack(payload, suffix=True)
                host_suffix_bytes += len(payload)
            self.stager.view[target:target + len(payload)] = payload
        for offset, tail, prefix in shared:
            page = self.stager.view[offset:tail + nz_page.suffix_bytes]
            nz_page.restore(page, prefix, bytes(self.stager.view[tail:tail + nz_page.suffix_bytes]))
        counts.update(disk_ns=cache_start - read_start, staging_ns=read_start - start,
                      cached_pages=whole_hits, host_cache_ns=time.perf_counter_ns() - cache_start if hits or shared else 0)
        if host_suffix_bytes:
            counts["host_suffix_bytes"] = host_suffix_bytes
        if shared:
            counts["shared_prefix_bytes"] = sum(len(prefix) for _, _, prefix in shared)
        return counts

    def load(self, pages, address):
        counts = self.read(pages)
        counts.update(self.upload(address, len(pages) * self.spec.page_bytes))
        return counts
