"""Replay can only score work that agrees with both TP2 and scheduler traces."""

import unittest

from macro.qwen35_mixed_audit import trace
from macro.qwen35_mixed_replay import confirmation, plan
from macro.qwen35_mixed_results import compare, snapshots, timing


class TestMixedReplay(unittest.TestCase):
    def setUp(self):
        self.jobs = [dict(record=i) for i in range(129, 193)]
        self.rows = [dict(policy="shared", requests=[
            dict(request_id="cmpl-a", prompt_tokens=4878),
            dict(request_id="cmpl-b", prompt_tokens=3050)])]
        self.loads = {"cmpl-a": dict(request_id="cmpl-a-0-abc", tokens=4096)}
        self.steps = [
            dict(step=3, decodes=0, policy="shared", prefill=[["cmpl-b-0-xyz", 0, 2048]]),
            dict(step=7, decodes=1, policy="shared",
                 prefill=[["cmpl-b-0-xyz", 2048, 1002], ["cmpl-a-0-abc", 4096, 782]])]

    def policy(self, name):
        self.rows[0]["policy"] = name
        for step in self.steps:
            step["policy"] = name

    def audit(self):
        return trace(self.rows, self.steps, self.loads)

    def test_same_state_does_not_imply_same_source(self):
        self.policy("by_state")
        stats, together = self.audit()
        self.assertEqual(together, {"cmpl-b"})
        self.assertEqual(stats[0]["mixed_io"], 1)
        self.assertEqual(stats[0]["mixed_state"], 0)
        self.policy("by_source")
        with self.assertRaisesRegex(ValueError, "mixed reload"):
            self.audit()
        self.policy("single")
        with self.assertRaisesRegex(ValueError, "multiple prefills"):
            self.audit()

    def test_local_continuation_can_run_before_reload(self):
        part = self.steps[1]["prefill"].pop()
        self.steps.append(dict(step=8, decodes=1, prefill=[part]))
        self.policy("by_source")
        stats, together = self.audit()
        self.assertFalse(together)
        self.assertEqual(stats[0]["steps"], 3)

    def test_no_missing_or_partial_suffix(self):
        self.steps[1]["prefill"][1][2] -= 1
        with self.assertRaisesRegex(ValueError, "missing prefill"):
            self.audit()
        self.policy("intact")
        with self.assertRaisesRegex(ValueError, "extra split"):
            self.audit()

    def test_unpaired_remote_offset_and_worker_id(self):
        self.loads["cmpl-a"]["tokens"] = 2048
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.audit()
        self.loads["cmpl-a"].update(request_id="cmpl-a-0-other", tokens=4096)
        with self.assertRaisesRegex(ValueError, "ID drift"):
            self.audit()

    def test_order_policy_and_same_wave(self):
        self.steps[0]["policy"] = "intact"
        with self.assertRaisesRegex(ValueError, "policies"):
            self.audit()
        self.steps[0]["policy"] = "shared"
        self.steps[0]["step"] = 7
        with self.assertRaisesRegex(ValueError, "step"):
            self.audit()
        self.steps[0]["step"] = 3
        self.rows.append(dict(policy="shared", requests=[self.rows[0]["requests"].pop(0)]))
        with self.assertRaisesRegex(ValueError, "waves"):
            self.audit()

    def test_counterbalancing_and_probe(self):
        for method, count in ((plan, 137), (confirmation, 53)):
            schedule = list(method(self.jobs))
            self.assertEqual(len(schedule), count)
            for phase, _, _, _, group, salt in schedule:
                self.assertEqual(len(group), 8)
                if phase == "probe":
                    self.assertEqual([j["record"] for j, s in zip(group, salt) if not s], [150])
                else:
                    self.assertEqual(salt, [phase != "reload"] * 8)
            for i in range(8):
                arms = [[a for p, r, a, w, *_ in schedule
                         if p == "reload" and r == rep and w == i] for rep in (0, 1)]
                self.assertEqual(arms[0], arms[1][::-1])

    def test_output_order_and_time_weighting(self):
        jobs = [dict(record=j, first_sha256="first", output_sha256=str(j),
                     ttft_ms=1, latency_ms=2) for j in (150, 148)]
        base = {j["record"]: j.copy() for j in reversed(jobs)}
        jobs[0]["output_sha256"] = "other"
        self.assertEqual(compare(jobs, base), dict(n=2, first=2, full=1, diff=[150]))
        rows = [dict(elapsed_s=t, requests=jobs) for t in (2, 6)]
        self.assertEqual(timing(rows)["output_tps"], 8)

    def test_digest_requires_both_ranks(self):
        key = "f" * 64
        data = dict(manifest=dict(header=dict(schema=1, capacity=8192, stride=128),
                                  entries=[dict(key=key, first_page=0, tokens=4096)]),
                    jobs=[dict(record=150, prefix_sha256=key)])
        current = {key: [["a", "b"], ["c", "d"]]}
        prior = {key: {"sync": current[key], "async": [["a", "b"], ["c", "e"]]}}
        result = snapshots(data, current, prior)
        self.assertEqual(result["sync"], dict(attention=[150], gdn=[150]))
        self.assertEqual(result["async"], dict(attention=[150], gdn=[]))
