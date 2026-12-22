import io
import json
import unittest
from types import SimpleNamespace

from test_cost_connector import connector_class
from superload.integrations.reload_cost import QueuedReloadBudget, ReloadCosts


class QueueCostTest(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.options = dict(
            reload_policy="queued_cost", reload_max_pending_mib=142,
            reload_costs=dict(prefill_us_per_token=55, read_mib_s=400, overhead_ms=20, margin_ms=15),
        )
        costs = ReloadCosts.parse(self.options, "load")
        self.q = QueuedReloadBudget(costs, 142, lambda: self.now * 1_000_000)

    def test_config(self):
        for limit in [True, 0, -1, 2.5, "128", None]:
            with self.assertRaises(ValueError):
                ReloadCosts.parse(self.options | dict(reload_max_pending_mib=limit), "dynamic")
        for mode, policy in [("seed", "queued_cost"), ("load", "cost"), ("dynamic", "always")]:
            with self.assertRaises(ValueError):
                ReloadCosts.parse(self.options | dict(reload_policy=policy), mode)

    def test_no_credit_before_dispatch_or_after_idle(self):
        q = self.q
        self.now = 5000
        q.reserve("x", 4096)
        self.now += 500
        self.assertEqual(q.estimate(4096).queue_ms, 197.5)
        q.dispatch(["x"])
        self.now += 184
        self.assertFalse(q.estimate(4096).reload)
        self.now += 1
        self.assertTrue(q.estimate(4096).reload)
        self.assertEqual(q.estimate(4096).queue_ms, 12.5)
        self.assertEqual(q.pages, 71)
        self.now += 300
        self.assertTrue(q.estimate(6144).limited)
        self.assertFalse(q.estimate(6144).reload)
        self.assertEqual(q.estimate(6144).queue_ms, 0)
        self.assertEqual(q.pages, 71)
        with self.assertRaisesRegex(RuntimeError, "limit"):
            q.reserve("overflow", 6144)
        q.complete(["x", "x"])
        self.assertTrue(q.estimate(6144).reload)

    def test_charge_elapsed_once_and_handle_out_of_order_events(self):
        q = self.q
        for key in ("one", "two"):
            q.reserve(key, 4096)
        q.dispatch(["one", "two"])
        self.now = 60
        self.assertEqual(q.estimate(4096).queue_ms, 335)
        q.complete(iter(["two", "two", "absent"]))
        self.assertEqual(q.estimate(4096).queue_ms, 137.5)
        self.assertEqual(q.pages, 71)
        q.complete(None)
        q.complete({"one"})
        self.assertFalse(q.dispatched or q.remaining or q.pages)
        with self.assertRaises(RuntimeError):
            q.dispatch(["absent"])

    def test_connector_handoff_and_decision_log(self):
        c = object.__new__(connector_class())
        c.budget, c.decisions, c.pending = self.q, io.StringIO(), []
        c.pending_prefixes, c.dynamic = None, None
        c.mode, c.prefill_policy = "load", "shared"
        c.index = SimpleNamespace(match=lambda _: ("key", 4096))
        c._snapshot = lambda rid, *args: SimpleNamespace(request_id=rid)
        blocks = SimpleNamespace(get_block_ids=lambda: [])
        req = SimpleNamespace(request_id="one", prompt_token_ids=[1] * 4097, cache_salt=None,
                              mm_features=None, lora_request=None, prompt_embeds=None)
        self.assertEqual(c.get_num_new_matched_tokens(req, 0), (4096, True))
        c.update_state_after_alloc(req, blocks, 4096)
        self.now = 500
        self.assertEqual(len(c.build_connector_meta(None).transfers), 1)
        self.assertEqual(self.q.dispatched, {"one"})
        self.now += 185
        req.request_id = "two"
        self.assertEqual(c.get_num_new_matched_tokens(req, 0), (4096, True))
        c.update_state_after_alloc(req, blocks, 4096)
        self.assertEqual(len(c.build_connector_meta(None).transfers), 1)
        self.now += 500
        req.request_id = "three"
        self.assertEqual(c.get_num_new_matched_tokens(req, 0), (0, False))
        c.update_state_after_alloc(req, blocks, 0)
        rows = [json.loads(s) for s in c.decisions.getvalue().splitlines()]
        self.assertEqual([r["limited"] for r in rows], [False, False, True])
        self.assertEqual(rows[-1]["pending_pages"], 142)
        c.update_connector_output(SimpleNamespace(finished_recving={"one", "two"}))
        self.assertEqual(self.q.pages, 0)
