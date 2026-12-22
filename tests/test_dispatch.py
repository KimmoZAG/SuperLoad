import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from test_cost_connector import connector_class
from superload.integrations.dispatch import ReloadOrder
from superload.integrations.dynamic import payload_bytes
from superload.integrations.hybrid import PAGE, Snapshot
from superload.integrations.reload_cost import ReloadCosts


class DispatchTest(unittest.TestCase):
    def setUp(self):
        self.costs = ReloadCosts(55, 400, 20, 15)
        self.batch = [
            Snapshot("a", "a", (), 6144, 0),
            Snapshot("b", "b", (), 8192, 91, 4096),
            Snapshot("c", "c", (), 4096, 202),
        ]

    def order(self, policy):
        return ReloadOrder(dict(reload_order=policy), "dynamic", self.costs)

    def test_default_and_validation(self):
        self.assertIs(ReloadOrder({}, "load", None).arrange(self.batch), self.batch)
        for mode, order in [("load", "benefit"), ("seed", "shortest"), ("load", "bad")]:
            with self.assertRaises(ValueError):
                ReloadOrder(dict(reload_order=order), mode, None)

    def test_only_external_suffix_counts_and_ties_are_stable(self):
        short = self.order("shortest")
        benefit = self.order("benefit")
        a, b, c = self.batch
        self.assertEqual(short.arrange(self.batch), [b, c, a])
        self.assertEqual(benefit.arrange([b, a, c]), [a, b, c])
        self.assertEqual(self.batch, [a, b, c])
        with self.assertRaises(ValueError):
            short.arrange([a, Snapshot("x", "x", (), 2048, 0, 2048)])

    def test_worker_submits_original_extents_to_their_own_destinations(self):
        worker = object.__new__(connector_class())
        worker.reload_order = self.order("shortest")
        worker.mode, worker.dynamic, worker.span_upload = "dynamic", True, True
        worker.active, worker.scheduler, worker.window, worker.device = {}, Mock(), Mock(), "npu"
        worker._get_connector_metadata = lambda: SimpleNamespace(transfers=self.batch)
        torch = worker.start_load_kv.__globals__["torch"]
        torch.empty = Mock(return_value=SimpleNamespace(data_ptr=lambda: 1000 * PAGE))
        torch.uint8 = "uint8"

        def spans(t):
            resident = 10240 * t.cached_tokens
            if resident:
                yield None, resident
            yield 100 + t.first_page * PAGE, payload_bytes(t.tokens) - resident

        worker._spans = spans
        submits = []
        def submit(offsets, destinations):
            submits.append((list(offsets), list(destinations)))
            return len(submits)

        worker.scheduler.submit_spans.side_effect = submit
        worker.scheduler.submit_scattered.side_effect = submit
        worker.start_load_kv(None)
        self.assertEqual(list(worker.active), ["b", "c", "a"])
        self.assertEqual([p[0][0] for p in submits], [131, 202, 0])
        self.assertEqual([len(p[0]) for p in submits], [71, 71, 91])
        for t in self.batch:
            future, _, pages, actual, _ = worker.active[t.request_id]
            self.assertIs(actual, t)
            self.assertEqual(submits[future - 1][0], [i for i, _ in pages])
            self.assertEqual(pages[0][1][0][0], 100 + t.first_page * PAGE)
        self.assertEqual([t.request_id for t in self.batch], ["a", "b", "c"])
