import unittest

from superload.integrations.reload_cost import QueuedReloadBudget, ReloadCosts


class TestMeasuredCosts(unittest.TestCase):
    def setUp(self):
        self.opts = dict(
            reload_policy="cost",
            reload_costs=dict(prefill_us_per_token=55, read_mib_s=400, overhead_ms=20, margin_ms=15),
            reload_profile={"4096": dict(service_ms=250, saved_ms=265),
                            "6144": dict(service_ms=180, saved_ms=410)},
        )

    def test_measured_tie_and_unseen_lengths(self):
        profile = ReloadCosts.parse(self.opts, "dynamic")
        self.assertFalse(profile.estimate(4096, 0).reload)
        self.assertTrue(profile.estimate(6144, 0).reload)
        self.assertFalse(profile.estimate(6144, 91).reload)
        self.assertEqual(profile.estimate(4096, 0).pages, 71)
        base = ReloadCosts(**self.opts["reload_costs"])
        for length in (128, 2048, 4095, 4097, 8192):
            self.assertEqual(profile.estimate(length, 71), base.estimate(length, 71))
        self.opts["reload_profile"]["4096"]["service_ms"] = 1
        self.assertEqual(profile.estimate(4096, 0).service_ms, 250)

    def test_zero_savings_falls_back_to_recompute(self):
        self.opts["reload_profile"]["6144"]["saved_ms"] = 0
        self.assertFalse(ReloadCosts.parse(self.opts, "load").estimate(6144, 0).reload)

    def test_queued_service_ages_only_after_dispatch(self):
        now = 0
        opts = self.opts | dict(reload_policy="queued_cost", reload_max_pending_mib=182)
        q = QueuedReloadBudget(ReloadCosts.parse(opts, "load"), 182, lambda: now * 10**6)
        q.reserve("a", 6144)
        now = 500
        self.assertEqual(q.estimate(6144).queue_ms, 180)
        q.dispatch(["a"])
        now += 80
        self.assertEqual(q.estimate(6144).queue_ms, 100)
        q.reserve("b", 6144)
        self.assertTrue(q.estimate(6144).limited)
        q.complete({"a", "b"})
        self.assertEqual(q.estimate(6144).queue_ms, 0)

    def test_bad_config(self):
        good = self.opts["reload_profile"]["4096"]
        bad = [None, [], {}, {"4096": {}}, {"4096": dict(good, extra=2)}]
        bad += [{k: good} for k in (0, "0", "-2", "04096", " 120", "４")]
        bad += [{"4096": dict(good, service_ms=n)} for n in (None, False, 0, -1, float("inf"))]
        bad += [{"4096": dict(good, saved_ms=n)} for n in (True, -1, float("nan"))]
        for rows in bad:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                ReloadCosts.parse(self.opts | dict(reload_profile=rows), "dynamic")
        with self.assertRaises(ValueError):
            ReloadCosts.parse(dict(reload_profile=self.opts["reload_profile"]), "dynamic")
