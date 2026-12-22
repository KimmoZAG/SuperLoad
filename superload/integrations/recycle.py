"""Extent selection for the single TP2 scheduler. No file or worker I/O."""

from collections import OrderedDict


class PagePool:
    """Select an intact span while leaving active reads and staged writes alone."""

    def __init__(self, capacity, policy, entries):
        self.capacity = capacity
        self.policy = policy
        self.order = OrderedDict.fromkeys(entries)
        self.readers = {}
        self.evictions = 0
        self.reclaimed = 0

    def pin(self, request_id, key):
        if key not in self.order or request_id in self.readers:
            raise RuntimeError("invalid snapshot pin")
        self.readers[request_id] = key
        if self.policy == "lru":
            self.order.move_to_end(key)

    def complete(self, request_ids):
        for request_id in request_ids or ():
            self.readers.pop(request_id, None)

    def retire(self, victims):
        for victim in victims:
            del self.order[victim.key]
            self.evictions += 1
            self.reclaimed += victim.blocks

    def plan(self, entries, pending, blocks, *, keep=()):
        """First fit with the smallest FIFO/LRU cutoff. Never remove bystanders.

        If the oldest unpinned entry is isolated and too small, freeing it
        may not help at all. Find the earliest age cutoff allowing a hole,
        then retire only snapshots intersecting that hole.
        """
        if blocks > self.capacity:
            return None
        pinned = set(self.readers.values())
        pinned.update(keep)
        ages = {k: i for i, k in enumerate(self.order, 1) if k not in pinned}
        protected = len(self.order) + 1
        spans = sorted(
            (e.first_page, e.first_page + e.blocks, ages.get(e.key, protected))
            for group in (entries, pending) for e in group.values()
        )

        def fit(cutoff):
            cursor = 0
            for start, end, age in spans:
                if start - cursor >= blocks:
                    return cursor
                if age > cutoff:
                    cursor = end
            return cursor if cursor + blocks <= self.capacity else None

        free = fit(0)
        if free is not None:
            return free, ()
        lo, hi = 1, len(self.order)
        while lo < hi:
            mid = (lo + hi) // 2
            if fit(mid) is None:
                lo = mid + 1
            else:
                hi = mid
        page = fit(hi)
        if page is None:
            return None
        victims = tuple(e for e in entries.values()
                        if page < e.first_page + e.blocks and e.first_page < page + blocks)
        return page, victims
