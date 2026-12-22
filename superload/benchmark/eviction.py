"""Serial TP2 capacity and write-budget projections from anonymized 16-token blocks."""

import argparse
import hashlib
import json
import math
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

from ..integrations.dynamic import BLOCK, DynamicConfig
from ..integrations.reload_cost import ReloadCosts

ADMISSIONS = ("always", "second_touch", "adaptive")
POLICIES = ("append", "fifo", "lru", "lfu", "gdsf")
DEFAULT_COSTS = ReloadCosts(55, 400, 20, 15)


def prepare(rows, stride=128):
    """Intern a chain of exact block subsequences. No future demand enters the policy."""
    if type(stride) is not int or stride not in (128, 256, 512, 1024, BLOCK):
        raise ValueError("invalid stride")
    ids = {}
    plan = []
    rows = list(rows)
    for row in rows:
        time = row["timestamp"]
        if type(time) not in (int, float) or not math.isfinite(time) or time < 0:
            raise ValueError("invalid arrival")
    for row in sorted(rows, key=lambda r: r["timestamp"]):
        n, hashes = row["input_length"], row["hash_ids"]
        if (
            type(n) is not int
            or n < 1
            or not isinstance(hashes, list)
            or len(hashes) * 16 < n
            or any(type(block) is not int for block in hashes)
        ):
            raise ValueError("invalid input length or anonymous block sequence")
        if n + 16 > 12288:
            plan.append(None)
            continue
        bounds = list(range(stride, min(n + 1, BLOCK), stride))
        bounds.extend(range(BLOCK, n + 1, BLOCK))
        prefix = start = 0
        keys = []
        for length in bounds:
            end = length // 16
            prefix = ids.setdefault((prefix, tuple(hashes[start:end])), len(ids) + 1)
            keys.append((length, prefix))
            start = end
        assert (keys[-1][0] if keys else 0) == DynamicConfig.boundary_for(n, stride)
        plan.append((n, keys))
    return plan


@dataclass
class Resident:
    pages: int
    value: float
    score: float
    reads: int = 0


class Cache:
    def __init__(self, capacity, budget, policy):
        if (
            type(capacity) is not int
            or capacity < 1
            or type(budget) is not int
            or budget < 0
            or policy not in POLICIES
        ):
            raise ValueError("invalid capacity, cumulative budget or policy")
        self.capacity, self.budget, self.policy = capacity, budget, policy
        self.entries = OrderedDict()
        self.pages = self.written = 0
        self.age = 0.0

    def read(self, key, stats):
        entry = self.entries[key]
        if not entry.reads:
            stats["first_use_mib"] += entry.pages
        entry.reads += 1
        entry.score = self.age + (1 + entry.reads) * entry.value
        if self.policy != "fifo":
            self.entries.move_to_end(key)
        stats["reads"] += 1
        stats["tokens"] += key[0]
        stats["read_mib"] += entry.pages

    def evict(self):
        if self.policy == "lfu":
            victim = min(self.entries, key=lambda k: self.entries[k].reads)
        elif self.policy == "gdsf":
            victim = min(self.entries, key=lambda k: self.entries[k].score)
            self.age = self.entries[victim].score
        else:
            victim = next(iter(self.entries))
        pages = self.entries.pop(victim).pages
        self.pages -= pages
        return pages

    def write(self, key, quote, stats):
        pages = quote.pages
        if key in self.entries:
            return
        # Never evict anything for a write that cannot subsequently be admitted.
        if pages > self.capacity or (
            self.policy == "append" and self.pages + pages > self.capacity
        ):
            stats["capacity_rejects"] += 1
            return
        if self.written + pages > self.budget:
            stats["budget_rejects"] += 1
            return
        while self.pages + pages > self.capacity:
            stats["evictions"] += 1
            stats["evicted_mib"] += self.evict()
        value = max(0, quote.saved_ms - quote.service_ms - quote.margin_ms) / pages
        self.entries[key] = Resident(pages, value, self.age + value)
        self.pages += pages
        self.written += pages
        stats["writes"] += 1
        stats["write_mib"] += pages


FIELDS = (
    "requests",
    "skipped",
    "candidates",
    "reads",
    "tokens",
    "read_mib",
    "first_use_mib",
    "writes",
    "write_mib",
    "evictions",
    "evicted_mib",
    "capacity_rejects",
    "budget_rejects",
)


def replay(
    plan, admission, policy, *, capacity, budget, minimum=4096, fill=129, costs=DEFAULT_COSTS
):
    if admission not in (*ADMISSIONS, "bypass"):
        raise ValueError("invalid admission")
    if (
        type(fill) is not int
        or not 0 <= fill < len(plan)
        or type(minimum) is not int
        or minimum < 0
    ):
        raise ValueError("invalid fill or minimum")
    cache = Cache(capacity, budget, policy)
    history = OrderedDict()
    phases = {phase: Counter(dict.fromkeys(FIELDS, 0)) for phase in ("fill", "steady")}
    quotes = {}
    for pos, item in enumerate(plan):
        stats = phases["fill" if pos < fill else "steady"]
        if item is None:
            stats["skipped"] += 1
            continue
        stats["requests"] += 1
        n, keys = item
        if admission == "bypass" or not keys:
            continue
        target = keys[-1]
        reused = target in history
        if admission != "always":
            for key in keys:
                history[key] = None
                history.move_to_end(key)
                if len(history) > 4096:
                    history.popitem(last=False)
        hit = next((k for k in reversed(keys) if k[0] < n and k in cache.entries), None)
        if hit:
            stats["candidates"] += 1
            if quotes[hit[0]].reload:
                cache.read(hit, stats)
                continue
        if target[0] < minimum:
            continue
        if not (
            admission == "always"
            or reused
            or (admission == "adaptive" and 2 * cache.pages < capacity)
        ):
            continue
        if target[0] not in quotes:
            quotes[target[0]] = costs.estimate(target[0], 0)
        cache.write(target, quotes[target[0]], stats)
    return dict(
        **phases,
        resident_mib=cache.pages,
        written_mib=cache.written,
        unused_mib=cache.written - sum(p["first_use_mib"] for p in phases.values()),
    )


def matrix(
    path,
    *,
    capacity=8192,
    budget=65536,
    minimum=4096,
    stride=128,
    fill=129,
    costs=DEFAULT_COSTS,
    stop=None,
):
    data = Path(path).read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    if stop is not None:
        if type(stop) is not int or not 1 <= stop <= len(rows):
            raise ValueError("invalid trace limit")
        rows = sorted(rows, key=lambda r: r["timestamp"])[:stop]
    plan = prepare(rows, stride)
    config = dict(capacity=capacity, budget=budget, minimum=minimum, fill=fill, costs=costs)
    results = {"bypass": replay(plan, "bypass", "append", **config)}
    for admission in ADMISSIONS:
        for policy in POLICIES:
            results[f"{admission}/{policy}"] = replay(plan, admission, policy, **config)
    return dict(
        kind="serial-capacity-projection-v1",
        trace_sha256=hashlib.sha256(data).hexdigest(),
        config=dict(config, costs=asdict(costs), stride=stride, rows=len(plan)),
        results=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--capacity", type=int, default=8192, help="MiB per rank")
    parser.add_argument("--budget", type=int, default=65536, help="total writes in MiB per rank")
    parser.add_argument("--minimum", type=int, default=4096)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--fill", type=int, default=129)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--read-mib-s", type=float, default=400)
    args = vars(parser.parse_args())
    costs = ReloadCosts(55, args.pop("read_mib_s"), 20, 15)
    trace = args.pop("trace")
    print(json.dumps(matrix(trace, costs=costs, **args), indent=2))


if __name__ == "__main__":
    main()
