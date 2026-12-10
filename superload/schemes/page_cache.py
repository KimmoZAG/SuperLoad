"""Fixed-size host cache for original pages or XOR pairs of immutable file pages."""

from collections import Counter
from math import isfinite
from operator import index
from time import perf_counter_ns
from types import SimpleNamespace

from ..dataset.corpus import Extent, read_spans
from ..hardware.device import HostBuffer
from .local import LocalSource


def _xor_into(destination, left, right):
    # Bound the temporary Python integers even when a KV page is several MiB.
    for start in range(0, len(destination), 64 * 1024):
        end = min(start + 64 * 1024, len(destination))
        value = int.from_bytes(left[start:end], "little") ^ int.from_bytes(right[start:end], "little")
        destination[start:end] = value.to_bytes(end - start, "little")


class PageCache:
    def __init__(self, pairs, cached_pages, anchor_ttl_ms, parity_xor):
        self.pairs = tuple(tuple(map(index, pair)) for pair in pairs)
        self.cached_pages = tuple(map(index, cached_pages))
        if any(len(pair) != 2 for pair in self.pairs):
            raise ValueError("each parity pair must contain two pages")
        pages = (*self.cached_pages, *(page for pair in self.pairs for page in pair))
        if len(pages) != len(set(pages)) or any(page < 0 for page in pages):
            raise ValueError("cached pages and parity endpoints must be distinct nonnegative pages")
        if not isfinite(anchor_ttl_ms) or anchor_ttl_ms < 0:
            raise ValueError("anchor_ttl_ms must be finite and nonnegative")
        if parity_xor not in ("python", "numpy"):
            raise ValueError("parity_xor must be python or numpy")
        self._xor_into = _xor_into
        if parity_xor == "numpy" and self.pairs:
            import numpy as np

            def numpy_xor(destination, left, right):
                target, first, second = (np.frombuffer(buffer, dtype=np.uint8)
                                         for buffer in (destination, left, right))
                np.bitwise_xor(first, second, out=target)

            self._xor_into = numpy_xor
        self._ttl_ns = int(anchor_ttl_ms * 1_000_000)
        self._raw = {}
        self._paired = {}
        self._anchors = {}
        self._staging_ranges = {}

    def split_staging_slot(self, stack, source, range_bytes):
        buffer = source.stager
        if buffer.view.nbytes < 2 * range_bytes:
            return
        ranges = []
        for begin in range(0, buffer.view.nbytes - range_bytes + 1, range_bytes):
            view = buffer.view[begin:begin + range_bytes]
            stack.callback(view.release)
            stager = SimpleNamespace(address=buffer.address + begin, view=view)
            ranges.append(LocalSource(source.fd, stager, source.device, source.spec, source.layout, source.page_count))
        self._staging_ranges[source] = tuple(ranges)

    @property
    def raw_pages(self):
        return self._raw

    def prime(self, stack, source):
        page_bytes = source.spec.page_bytes

        def read(page, view):
            read_spans(source.fd, view, (Extent(page * page_bytes, 0, page_bytes),))

        for pages in (*((page,) for page in self.cached_pages), *self.pairs):
            if max(pages) >= source.page_count:
                raise ValueError("cache page outside the KV file")
            slot = HostBuffer(page_bytes)
            stack.callback(slot.close)
            read(pages[0], slot.view)
            if len(pages) == 1:
                self._raw[pages[0]] = slot.view
                continue
            first, second = pages
            with source.stager.view[:page_bytes] as scratch:
                read(second, scratch)
                self._xor_into(slot.view, slot.view, scratch)
            self._paired[first] = (second, slot.view)
            self._paired[second] = (first, slot.view)

    def take_source(self, free, pages, waiting_pages=()):
        now = perf_counter_ns()
        waiting = None
        leased = set()
        for source, (expiry, originals) in tuple(self._anchors.items()):
            if now < expiry:
                continue
            if waiting is None:
                waiting = {}
                for page, submitted in waiting_pages:
                    waiting[page] = min(waiting.get(page, submitted), submitted)
            # Only extend the anchor if its peer was already queued before expiration.
            if any(waiting.get(self._paired[page][0], now + 1) <= expiry for page, _ in originals):
                leased.add(source)
            else:
                del self._anchors[source]
        anchors = {page: (source, offset) for source, (_, offsets) in self._anchors.items()
                   for page, offset in offsets}
        required = {peer for page in pages if page in self._paired for peer, _ in (self._paired[page],)}
        protected = {entry[0] for peer, entry in anchors.items() if peer in required}
        if self._staging_ranges:
            def rank(entry):
                extent = entry[1]
                expiry = self._anchors.get(extent, (0, ()))[0]
                return extent in protected, extent in leased, expiry

            slot, source = min(((slot, extent) for slot in free
                                for extent in self._staging_ranges.get(slot, (slot,))), key=rank)
        else:
            slot = source = min(free, key=lambda slot: (slot in protected, slot in leased))
        free.remove(slot)
        self._anchors.pop(source, None)
        # One read worker owns free-slot reuse until this job returns. The copy worker
        # may still read anchor bytes, but only writes scratch beyond the payload.
        return slot, source, {page: entry for page, entry in anchors.items()
                              if page in required and entry[0] is not source}

    def remember(self, source, originals):
        if self._ttl_ns and originals:
            self._anchors.pop(source, None)
            self._anchors[source] = (perf_counter_ns() + self._ttl_ns, originals)

    def read(self, source, pages, anchors):
        page_bytes = source.spec.page_bytes
        view = source.stager.view
        spans = []
        hits = []
        originals = []
        for position, page in enumerate(pages):
            offset = position * page_bytes
            if page in self._raw:
                hits.append((offset, self._raw[page], None))
                continue
            if page in self._paired:
                peer, parity = self._paired[page]
                if peer in anchors:
                    hits.append((offset, parity, anchors[peer]))
                    continue
                # Same-chunk originals are read before any reconstruction.
                anchors[page] = (source, offset)
                originals.append((page, offset))
            file_offset = page * page_bytes
            if (spans and spans[-1].offset + spans[-1].size == file_offset
                    and spans[-1].target + spans[-1].size == offset):
                prev = spans[-1]
                spans[-1] = Extent(prev.offset, prev.target, prev.size + page_bytes)
            else:
                spans.append(Extent(file_offset, offset, page_bytes))

        if not hits:
            return source.read(pages), originals
        start = perf_counter_ns()
        calls, amount = read_spans(source.fd, view, spans)
        counts = Counter(storage_bytes=amount, read_calls=calls, disk_ns=perf_counter_ns() - start)
        start = perf_counter_ns()
        for offset, data, anchor in hits:
            with view[offset:offset + page_bytes] as target:
                if anchor is None:
                    target[:] = data
                    counts["cached_pages"] += 1
                else:
                    peer_source, peer_offset = anchor
                    with peer_source.stager.view[peer_offset:peer_offset + page_bytes] as original:
                        self._xor_into(target, data, original)
                    counts["recovered_pages"] += 1
        counts["host_cache_ns"] = perf_counter_ns() - start
        return counts, originals
