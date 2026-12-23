import unittest
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from test_cost_connector import connector_class
from superload.integrations.hybrid import PAGE, Snapshot
from superload.integrations.reload_cost import QueuedReloadBudget, ReloadCosts

OPTS = dict(reload_policy="queued_cost", reload_max_pending_mib=142,
            reload_profile={"4096": dict(saved_ms=125, service_ms=100)},
            reload_costs=dict(prefill_us_per_token=30, read_mib_s=800, overhead_ms=5, margin_ms=5),
            reload_feedback=dict(alpha=0.25, ttl_s=10))


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.now = 0
        clock = lambda: self.now
        with patch("superload.integrations.reload_cost.monotonic_ns", clock):
            self.costs = ReloadCosts.parse(OPTS, "load")
        self.fb = self.costs.feedback
        self.q = QueuedReloadBudget(self.costs, 142, clock)
        self.cls = connector_class()

    def start(self, key="a", length=4096):
        self.q.reserve(key, length)
        self.q.dispatch([key])

    def test_two_workers_different_steps_slow_rank_and_expiry(self):
        host = object.__new__(self.cls)
        host.dynamic, host.index, host.budget = NS(async_pages=142), Mock(), self.q
        self.start()
        for rank, ms in enumerate((20, 800)):
            worker = object.__new__(self.cls)
            worker.service_samples = []
            worker.policy, worker.rank, worker.options = "fifo", rank, {}
            worker.stats = worker.writer = worker.ack = None
            f = Future()
            f.set_result(NS(bytes_copied=71*PAGE, cached_pages=0, ready_ms=ms))
            worker.active = {"a": (f, None, range(71), Snapshot("a", "key", (), 4096), 0)}
            worker.window = NS(ready=lambda *_: {"a": 1})
            self.assertEqual(worker.get_finished(set()), (None, {"a"}))
            ack = worker.build_connector_worker_meta()
            self.assertIsNone(worker.build_connector_worker_meta())
            self.assertEqual(self.costs.estimate(4096, 0).service_ms, 100)
            host.update_connector_output(NS(kv_connector_worker_meta=ack, finished_recving={"a"} if rank else None))
        host.index.acknowledge.assert_not_called()
        self.assertEqual(self.q.pages, 0)
        self.assertEqual(self.q.estimate(4096).service_ms, 125)
        self.assertFalse(self.q.estimate(4096).reload)
        self.now += 10_000_000_000
        self.assertTrue(self.q.estimate(4096).reload)
        self.assertEqual(self.q.estimate(4096).service_ms, 100)

    def test_feedback_does_not_ack_another_ranks_writes(self):
        ack = self.cls.build_connector_worker_meta.__globals__["WriteAck"]
        a = ack((), (), (("x", 0, 4096, 60),))
        b = ack((1,), ("entry",), (("x", 1, 4096, 70),))
        for result in (a.aggregate(b), b.aggregate(a)):
            self.assertEqual(result.ranks, (1,))
            self.assertEqual(result.entries, ("entry",))
            self.assertCountEqual(result.samples, a.samples + b.samples)
        with self.assertRaises(RuntimeError):
            b.aggregate(ack((0,), ("other",)))

    def test_overlap_is_conservatively_excluded(self):
        self.start()
        self.start("b")
        self.assertTrue(self.q.estimate(4096).limited)
        for key in ("a", "b"):
            self.fb.collect([(key, r, 4096, 200) for r in range(2)])
            self.q.complete([key])
        self.assertEqual(self.fb.estimates, {})

    def test_incomplete_duplicate_and_invalid_measurements(self):
        first = ("a", 0, 4096, 90)
        for bad in [[], [first], [("z", 1, 4096, 10)], [("a", 1, 2048, 30)],
                    [("a", 1, 4096, float("nan"))], [first, ("a", 1, 4096, 10)]]:
            self.start()
            self.fb.collect([first] + bad)
            self.q.complete(["a"])
            self.assertEqual(self.fb.estimates, {})

    def test_lower_bound_queue_and_fallback(self):
        before = self.costs.estimate(2048, 0)
        self.start()
        self.fb.collect([("a", r, 4096, 1) for r in range(2)])
        self.q.complete(["a"])
        self.assertEqual(before, self.costs.estimate(2048, 0))
        self.start("b")
        self.assertEqual(self.q.estimate(4096).queue_ms, 87.5)
        self.assertEqual(self.q.estimate(4096).saved_ms, 125)

    def test_confirm_drift_then_return_to_baseline(self):
        with patch("superload.integrations.reload_cost.monotonic_ns", lambda: self.now):
            opts = OPTS | dict(reload_feedback=dict(alpha=0.25, ttl_s=10, confirm_pct=10))
            fb = ReloadCosts.parse(opts, "load").feedback

        def sample(ms):
            fb.reserve("a", 4096, False)
            fb.collect([("a", r, 4096, ms) for r in range(2)])
            fb.complete("a")
            return fb.service(4096)

        self.assertEqual([sample(v) for v in [200, 90, 85, 140, 140, 100, 110]],
                         [100, 100, 100, 100, 110, 110, 100])
        self.assertEqual(sample(60), 100)
        self.now += 10_000_000_000
        self.assertEqual(sample(60), 100)
        self.assertEqual(sample(60), 90)

    def test_invalid_confirmation_band(self):
        for invalid in (None, True, 0, 1.5, 100, "10"):
            with self.assertRaises(ValueError):
                ReloadCosts.parse(OPTS | dict(reload_feedback=dict(alpha=1, ttl_s=2, confirm_pct=invalid)), "load")

    def test_options(self):
        for bad in (None, {}, dict(alpha=True, ttl_s=4), dict(alpha=1, ttl_s=0),
                    dict(alpha=0, ttl_s=4), dict(alpha=2, ttl_s=4), dict(alpha=1, ttl_s=86401)):
            with self.assertRaises(ValueError):
                ReloadCosts.parse(OPTS | dict(reload_feedback=bad), "load")
        for key in ("reload_profile", "reload_policy"):
            with self.assertRaises(ValueError):
                ReloadCosts.parse({k: v for k, v in OPTS.items() if k != key}, "load")
