"""Negative checks for the diagnostic replay, its queue accounting and controls."""

import copy
import unittest

from macro.qwen35_write_replay import waves
from macro.qwen35_write_results import metrics


class WriteReplayTests(unittest.TestCase):
    def setUp(self):
        self.jobs = [{"record": i} for i in range(129, 193)]

    def test_cold_round_precedes_both_repeats_and_controls_bracket_first_repeat(self):
        rows = list(waves(self.jobs))
        self.assertEqual(len(rows), 41)
        self.assertEqual(rows[0], ("warmup", 0, self.jobs[:8]))
        for i, phase in enumerate(("control", "cold", "repeat", "control2", "repeat2")):
            group = rows[1 + i*8:1 + i*8 + 8]
            self.assertEqual([n for p, n, _ in group if p == phase], list(range(8)))
            self.assertEqual([j for _, _, part in group for j in part], self.jobs)

    def test_readback_controls_do_not_mix_in_writer_phases(self):
        entries = list(waves(self.jobs[:9], single=True, verify=True))
        self.assertEqual(len(entries), 28)
        self.assertTrue(all(len(group) == 1 for _, _, group in entries))
        self.assertEqual({phase for phase, _, _ in entries}, {"warmup", "control", "control2", "verify"})

    def test_compare_readers_and_unrestored_peers_separately(self):
        jobs = [dict(record=n, request_id=str(n), ttft_ms=10*n, output_count=16,
                     output_sha256="same", first_sha256="first") for n in (1, 2, 3)]
        controls = {j["record"]: copy.deepcopy(j) for j in jobs}
        jobs[1]["output_sha256"] = "different"
        rows = [dict(requests=jobs[:2], elapsed_s=3), dict(requests=jobs[2:], elapsed_s=1)]
        data = metrics(rows, {("1", "read"): ({"bytes": 71 << 20}, {})}, controls)
        self.assertEqual(data["matches"], {"first_sha256": 3, "output_sha256": 2})
        self.assertEqual(data["observations"], dict(read=1, peer=1, no_read=1))
        self.assertEqual(data["different_outputs"], dict(read=0, peer=1, no_read=0))
        self.assertEqual(data["output_tps"], 12)
        self.assertEqual(data["ttft_p95_ms"], 30)
        self.assertEqual(data["read_mib"], 71)
