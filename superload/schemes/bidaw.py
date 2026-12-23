"""Bidaw disk ordering and answer-aware cache replacement."""

from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass
from math import inf


def disk_priority(wait, blocks):
    # The constant term and fixed bytes per block cancel when comparing priorities.
    return wait / blocks, -blocks


@dataclass(frozen=True)
class Access:
    session: str
    pages: int
    distance: int | None


def ghost_hits(accesses, capacity, bucket):
    """Replay completed accesses with known future references inside the window."""
    future = defaultdict(deque)
    for index, access in enumerate(accesses):
        future[access.session].append(index)
    cached = {}
    occupied = 0
    hits, totals = Counter(), Counter()
    for access in accesses:
        session = access.session
        future[session].popleft()
        previous = cached.pop(session, 0)
        occupied -= previous
        if access.distance is not None:
            group = bucket(access.distance)
            totals[group] += 1
            hits[group] += previous >= access.pages
        if access.pages <= capacity and future[session]:
            cached[session] = access.pages
            occupied += access.pages
            while occupied > capacity:
                victim = max(cached, key=lambda item: future[item][0])
                occupied -= cached.pop(victim)
    return hits, totals


class ReusePredictor:
    """Estimate the next host-cache hit from observed per-session accesses."""

    def __init__(self, capacity, *, window=256, fit_every=64):
        self.capacity = capacity
        self.window = window
        self.fit_every = fit_every
        self._recent = OrderedDict()
        self._answers = OrderedDict()
        self._histories = {}
        self._history = Counter()
        self._window = deque(maxlen=window)
        self._lower = {}
        self._unfitted = 0
        self._hits = Counter()
        self._totals = Counter()

    def bucket(self, pages):
        if pages < self.capacity:
            return 0
        # Quarter-capacity buckets around the hit boundary, wider buckets farther out.
        width = max(1, self.capacity // 4)
        steps = (pages - self.capacity) // width
        return 1 + steps if steps < 8 else 7 + (steps - 6).bit_length()

    def answered(self, session, tokens):
        self._answers[session] = tokens
        self._answers.move_to_end(session)
        if len(self._answers) > self.window * 4:
            self._answers.popitem(last=False)

    def observe(self, session, pages):
        distance = None
        if session in self._recent:
            distance = 0
            for other in reversed(self._recent):
                if other == session:
                    break
                distance += self._recent[other]
            history = self._histories.setdefault(session, deque(maxlen=32))
            group = self.bucket(distance)
            history.append(group)
            self._history[group] += 1
            if session in self._answers:
                length_group = self._answers[session].bit_length()
                self._lower[length_group] = min(distance, self._lower.get(length_group, inf))
        self._recent[session] = pages
        self._recent.move_to_end(session)
        if len(self._recent) > self.window * 4:
            stale, _ = self._recent.popitem(last=False)
            self._histories.pop(stale, None)
        self._window.append(Access(session, pages, distance))
        self._unfitted += 1

    def training_window(self):
        if self._unfitted >= self.fit_every:
            self._unfitted = 0
            return tuple(self._window)
        return ()

    def fitted(self, result):
        self._hits, self._totals = result

    def _chance(self, group):
        if not group:
            return 1.0
        if self._totals[group]:
            return self._hits[group] / self._totals[group]
        if self._totals and group > max(self._totals):
            return 0.0
        return 1 / (1 + group)

    def potential(self, session):
        length = self._answers.get(session)
        floor = 0 if length is None else self.bucket(min(
            (distance for group, distance in self._lower.items() if group >= length.bit_length()), default=0))
        history = Counter(self._histories.get(session, ())) or self._history
        possible = [(group, count) for group, count in history.items() if group >= floor]
        if not possible:
            return self._chance(floor)
        return sum(count * self._chance(group) for group, count in possible) / sum(
            count for _, count in possible)
