import unittest
from collections import Counter

from macro.qwen35_pressure import ARMS, CAPACITY, options, order, paired, schedule, translate
from macro.qwen35_pressure_replay import probe
from macro.qwen35_pressure_results import audit_quote, timeline
from superload.integrations.dynamic import Entry


class PressureTest(unittest.TestCase):
    def test_each_arm_sees_the_same_pairs(self):
        self.assertEqual(len(list(probe())), 33)
        self.assertEqual(len(list(schedule())), 117)
        for name in ARMS:
            rows = [(phase, keys) for phase, arm, keys in schedule()
                    if arm == name and phase not in ("control", "control2", "warmup")]
            self.assertEqual(rows, list(paired()))
            self.assertEqual(len(rows), 18)
        positions, transitions = Counter(), Counter()
        for wave in range(18):
            arms = order(wave)
            positions.update(enumerate(arms))
            transitions.update(zip(arms, arms[1:]))
        self.assertEqual(len(positions), 36)
        self.assertEqual(len(transitions), 30)
        self.assertEqual(set(positions.values()), {3})
        self.assertEqual(set(transitions.values()), {3})

    def test_translate_only_within_window(self):
        for arm in ARMS:
            edge = Entry("key", 6144, CAPACITY - 91)
            physical = translate(edge, arm)
            self.assertEqual(physical.first_page + physical.blocks, CAPACITY * (ARMS.index(arm) + 1))
            self.assertEqual(translate(physical, arm, inverse=True), edge)
            with self.assertRaises(ValueError):
                translate(physical, ARMS[(ARMS.index(arm) + 1) % len(ARMS)], inverse=True)
            with self.assertRaises(ValueError):
                translate(Entry("key", 6144, edge.first_page + 1), arm)

    def test_controlled_contrasts(self):
        for a, b, fields in [
            ("append", "sync", {"eviction"}),
            ("sync", "touch", {"admission"}),
            ("demand", "early", {"reclaim_low_mib"}),
            ("early", "queue", {"reload_policy", "reload_max_pending_mib"}),
        ]:
            left, right = options(a), options(b)
            self.assertEqual({k for k in left.keys() | right.keys() if left.get(k) != right.get(k)}, fields)

    def test_mixed_producer_and_partial_overwrite_fail(self):
        jobs = {str(i): ("sync", {"record": i % 2}) for i in range(3)}
        plan = {str(i): dict(tokens=4096, prefix=str(i)) for i in range(2)}
        def event(i, page, kind="write"):
            return dict(request_id=f"{i}-0-tag", event=kind, tokens=4096, bytes=71 << 20,
                        prefix_sha256=str(i % 2), snapshot_page=page)
        for offset in (0, 70):
            with self.assertRaisesRegex(ValueError, "stale"):
                timeline([event(0, 320), event(1, 320 + offset), event(2, 320, "read")], jobs, plan, False)
        with self.assertRaisesRegex(ValueError, "partition"):
            timeline([event(0, 319)], jobs, plan, False)
        _, matched, _ = timeline([event(0, 320), event(1, 391), event(2, 320, "read")], jobs, plan, False)
        self.assertEqual(matched, {"2": "0"})

    def test_hard_limit_survives_elapsed_time(self):
        cfg = dict(reload_policy="queued_cost", reload_max_pending_mib=142,
                   reload_costs=dict(read_mib_s=400, overhead_ms=20, margin_ms=15, prefill_us_per_token=55))
        q = dict(tokens=4096, pages=71, pending_pages=142, queue_ms=0, saved_ms=225.28, service_ms=197.5,
                 margin_ms=15, limit_mib=142, limited=True, reload=False, allocated_tokens=0)
        audit_quote(q, cfg, 4096)
        with self.assertRaisesRegex(ValueError, "cost decision"):
            audit_quote(q | dict(reload=True, allocated_tokens=4096), cfg, 4096)
