import unittest
from collections import Counter
from dataclasses import asdict

from macro.qwen35_cost_replay import ARMS, schedule
from macro.qwen35_cost_results import decision_map
from superload.integrations.reload_cost import ReloadCosts


class CostTrialTest(unittest.TestCase):
    def test_balanced_orders_within_each_wave(self):
        rows = list(schedule())
        self.assertEqual(len(rows), 160)
        self.assertEqual(sum(e == 0 for e, *_ in rows), 32)
        for wave in range(8):
            orders = [[a for e, w, _, a in rows if w == wave and e == epoch]
                      for epoch in range(1, 5)]
            for values in [*orders, *zip(*orders, strict=True)]:
                self.assertCountEqual(values, ARMS)
            counts = Counter(pair for order in orders for pair in zip(order, order[1:]))
            self.assertEqual(counts, {(a, b): 1 for a in ARMS for b in ARMS if a != b})

    def test_decisions_match_allocations_and_queue_costs(self):
        costs = ReloadCosts(55, 400, 20, 15)
        decline = dict(**asdict(costs.estimate(4096, 71)),
                       request_id="cmpl-q-0-a", allocated_tokens=0)
        self.assertEqual(list(decision_map([decline], costs)), ["cmpl-q"])
        for events in [[decline, decline], [decline | dict(pending_pages=0)],
                       [decline | dict(allocated_tokens=4096)], [decline | dict(pages=1)]]:
            with self.assertRaises(ValueError):
                decision_map(events, costs)
