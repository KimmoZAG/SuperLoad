import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from superload.benchmark.eviction import Cache, DEFAULT_COSTS, matrix, prepare, replay


def row(start, length=4100, t=1):
    return dict(timestamp=t, input_length=length, hash_ids=[start] + [1] * ((length - 1) // 16))


class CapacityTest(unittest.TestCase):
    def test_full_prefix_and_strict_suffix(self):
        plan = prepare([row(1), row(2), row(1, 4096), row(1)])
        out = replay(plan, "always", "append", capacity=142, budget=200, fill=1)
        self.assertEqual(out["steady"]["reads"], 1)
        self.assertEqual(out["written_mib"], 142)
        self.assertEqual(out["unused_mib"], 71)

    def test_second_touch_and_half_full(self):
        plan = prepare([row(1), row(2), row(2), row(2)])
        opts = dict(capacity=142, budget=200, fill=1)
        self.assertEqual(replay(plan, "always", "append", **opts)["steady"]["reads"], 2)
        adaptive = replay(plan, "adaptive", "append", **opts)
        self.assertEqual(adaptive["fill"]["writes"], 1)
        self.assertEqual(adaptive["steady"]["reads"], 1)
        self.assertEqual(replay(plan, "second_touch", "append", **opts)["fill"]["writes"], 0)

    def test_reference_order(self):
        q = DEFAULT_COSTS.estimate(4096, 0)
        a, b, c = ((4096, i) for i in range(3))
        for policy, victim in [("fifo", a), ("lru", b), ("lfu", b), ("gdsf", b)]:
            with self.subTest(policy=policy):
                cache = Cache(142, 213, policy)
                stats = Counter()
                cache.write(a, q, stats)
                cache.write(b, q, stats)
                cache.read(a, stats)
                cache.write(c, q, stats)
                self.assertNotIn(victim, cache.entries)
                self.assertEqual(cache.pages, 142)
                self.assertEqual(stats["evictions"], 1)
                self.assertEqual(cache.written, 213)

    def test_frequency_and_recency_differ(self):
        plan = prepare([row(i) for i in (1, 1, 1, 2, 3, 1)])
        opts = dict(capacity=142, budget=213, fill=5)
        self.assertEqual(replay(plan, "always", "lru", **opts)["steady"]["reads"], 0)
        self.assertEqual(replay(plan, "always", "lfu", **opts)["steady"]["reads"], 1)

    def test_cost_per_page_changes_the_victim(self):
        plan = prepare(iter([row(1, 6200), row(2), row(3), row(1, 6200)]))
        opts = dict(capacity=162, budget=233, fill=3)
        self.assertEqual(replay(plan, "always", "fifo", **opts)["steady"]["reads"], 0)
        self.assertEqual(replay(plan, "always", "gdsf", **opts)["steady"]["reads"], 1)

    def test_rejection_does_not_evict(self):
        for policy in ("append", "fifo", "lru", "lfu", "gdsf"):
            with self.subTest(policy=policy):
                plan = prepare([row(1), row(2, 6200), row(3), row(1)])
                out = replay(plan, "always", policy, capacity=71, budget=100, fill=1)
                self.assertEqual(out["steady"]["reads"], 1)
                self.assertEqual(out["steady"]["evictions"], 0)

    def test_multiple_victims_for_one_large_entry(self):
        plan = prepare([row(1), row(2), row(3, 6200)])
        out = replay(plan, "always", "fifo", capacity=142, budget=233, fill=2)
        self.assertEqual(out["steady"]["evictions"], 2)
        self.assertEqual(out["resident_mib"], 91)
        self.assertEqual(out["written_mib"], 233)

    def test_no_future_leak_or_implicit_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace"
            rows = [row(2, t=2), row(1, t=1), row(1, t=2), row(3, 13000, t=3)]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            out = matrix(path, capacity=71, budget=71, fill=1)
            self.assertEqual(out["results"]["always/append"]["steady"]["reads"], 1)
            for arm in out["results"].values():
                self.assertLessEqual(arm["written_mib"], 71)
                self.assertEqual(arm["steady"]["skipped"], 1)
            self.assertEqual(out["results"]["bypass"]["written_mib"], 0)
            self.assertEqual(
                matrix(path, budget=0, fill=1)["results"]["adaptive/lru"]["steady"]["reads"], 0
            )

    def test_malformed_trace(self):
        for change in ({"timestamp": float("nan")}, {"input_length": True}, {"hash_ids": [1]}):
            with self.assertRaises(ValueError):
                prepare([row(0) | change])
        with self.assertRaises(ValueError):
            replay(prepare([row(1)]), "adaptive", "fifo", capacity=1, budget=20, fill=1)
