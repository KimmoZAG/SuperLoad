"""Verify the vLLM lifecycle across distinct workers without a device runtime."""

import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from test_cost_connector import connector_class
from superload.integrations.dynamic import Entry


class WriteLifecycleTest(unittest.TestCase):
    def setUp(self):
        cls = connector_class()
        self.left, self.right, self.host = (object.__new__(cls) for _ in range(3))
        self.entry = Entry("test", 4096, 0)
        for rank, worker in enumerate((self.left, self.right)):
            worker.stats = io.StringIO()
            worker.ack = None
            worker.rank = rank
            worker.writer = Mock()
            worker.writer.poll.return_value = [(self.entry, dict(event="write"))]
        self.host.mode = "dynamic"
        self.host.budget = None
        self.host.dynamic = SimpleNamespace(async_pages=100)
        self.host.index = Mock()
        self.host.write_candidates = {}
        self.host.pending = []
        self.host.pending_prefixes = None

    def test_same_step_aggregation(self):
        a = self.left.build_connector_worker_meta()
        b = self.right.build_connector_worker_meta()
        ack = a.aggregate(b)
        self.host.update_connector_output(SimpleNamespace(kv_connector_worker_meta=ack))
        self.host.index.acknowledge.assert_called_once_with((0, 1), (self.entry,))
        self.host.index.publish.assert_not_called()
        for worker in (self.left, self.right):
            self.assertEqual(json.loads(worker.stats.getvalue())["rank"], worker.rank)
        with self.assertRaises(RuntimeError):
            a.aggregate(a)

    def test_independent_completions_do_not_admit_a_second_batch(self):
        host = self.host
        host.index.pending = {"test": self.entry}
        self.right.writer.poll.side_effect = [None, [(self.entry, {})]]
        self.assertIsNone(self.right.build_connector_worker_meta())
        for rank, worker in enumerate((self.left, self.right)):
            ack = worker.build_connector_worker_meta()
            host.update_connector_output(SimpleNamespace(kv_connector_worker_meta=ack))
            host.index.acknowledge.assert_called_with((rank,), (self.entry,))
            if not rank:
                host.write_candidates["new"] = [9] * 4140
                new = SimpleNamespace(req_id="new", num_computed_tokens=0)
                step = SimpleNamespace(scheduled_new_reqs=[new], num_scheduled_tokens={"new": 4096})
                self.assertFalse(host.build_connector_meta(step).saves)
                self.assertFalse(host.write_candidates)
                host.index.reserve.assert_not_called()

    def test_shutdown_drains_before_lock_release_even_on_failure(self):
        worker = self.left
        worker.dynamic = True
        worker.scheduler = worker.decisions = None
        worker.store = Mock()
        closed = []

        def fail():
            closed.append("writer")
            raise OSError("failed fsync")

        worker.writer.close.side_effect = fail
        worker.store.close.side_effect = lambda: closed.append("store")
        with self.assertRaises(OSError):
            worker.shutdown()
        self.assertEqual(closed, ["writer", "store"])
