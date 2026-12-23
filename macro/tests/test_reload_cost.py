import unittest

from superload.integrations.reload_cost import ReloadBudget, ReloadCosts


class TestReloadCost(unittest.TestCase):
    def setUp(self):
        self.params = dict(prefill_us_per_token=55, read_mib_s=400, overhead_ms=20, margin_ms=15)
        self.costs = ReloadCosts(**self.params)
        self.budget = ReloadBudget(self.costs)

    def test_explicit_calibration_is_required(self):
        self.assertIsNone(ReloadCosts.parse({}, "dynamic"))
        options = dict(reload_policy="cost", reload_costs=self.params)
        for mode in ("load", "dynamic"):
            self.assertEqual(ReloadCosts.parse(options, mode), self.costs)
        for invalid in [dict(reload_policy="cost"), dict(reload_costs=self.params),
                        dict(reload_policy="fifo"), options | dict(reload_costs={}),
                        options | dict(reload_costs=self.params | dict(unused=1))]:
            with self.assertRaises(ValueError):
                ReloadCosts.parse(invalid, "dynamic")
        with self.assertRaises(ValueError):
            ReloadCosts.parse(options, "seed")

    def test_bad_units_fail_before_serving(self):
        for name in self.params:
            for v in [-1, True, None, "10", float("nan"), float("inf")]:
                with self.assertRaises(ValueError):
                    ReloadCosts(**(self.params | {name: v}))
        for name in ("prefill_us_per_token", "read_mib_s"):
            with self.assertRaises(ValueError):
                ReloadCosts(**(self.params | {name: 0}))

    def test_short_hits_still_pay_for_the_full_gdn_state(self):
        short = self.budget.estimate(128)
        self.assertEqual(short.pages, 32)
        self.assertEqual(short.service_ms, 100)
        self.assertFalse(short.reload)
        self.assertFalse(self.budget.estimate(2048).reload)
        long = self.budget.estimate(4096)
        self.assertEqual(long.pages, 71)
        self.assertAlmostEqual(long.saved_ms, 225.28)
        self.assertTrue(long.reload)

    def test_ties_recompute(self):
        self.assertFalse(ReloadCosts(250, 1000, 0, 0).estimate(128, 0).reload)

    def test_dry_probes_do_not_reserve_and_completion_is_idempotent(self):
        self.assertEqual(self.budget.estimate(4096), self.budget.estimate(4096))
        self.assertEqual(self.budget.pages, 0)
        self.budget.reserve("a", 4096)
        with self.assertRaises(RuntimeError):
            self.budget.reserve("a", 4096)
        quote = self.budget.estimate(6144)
        self.assertFalse(quote.reload)
        self.assertEqual(quote.queue_ms, 177.5)
        self.budget.reserve("b", 6144)
        self.budget.complete(None)
        self.assertEqual(self.budget.pages, 162)
        self.budget.complete(["a", "a", "unknown"])
        self.assertEqual(self.budget.pages, 91)
        self.budget.complete({"b"})
        self.assertTrue(self.budget.estimate(6144).reload)
        self.assertEqual(self.budget.pages, 0)
