import copy
import gzip
import hashlib
import json
import unittest
from pathlib import Path

from macro.qwen35_adaptive import ARMS
from macro.qwen35_adaptive_report import report, summarize_arm


class FiveArmTrial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).parents[1] / "diagnostics/qwen35-adaptive-20261223"
        cls.identity = json.loads((root / "identity.json").read_bytes())
        cls.payload = (root / "measurements.json.gz").read_bytes()
        cls.data = json.loads(gzip.decompress(cls.payload))
        cls.summary = (root / "summary.json").read_bytes().replace(b"\r\n", b"\n")

    def test_pinned_inputs_and_all_arms(self):
        for name, content in [("summary.json", self.summary), ("measurements.json.gz", self.payload)]:
            self.assertEqual(self.identity["files_sha256"][name], hashlib.sha256(content).hexdigest())
        self.assertEqual(self.identity["arm_order"], list(ARMS))
        self.assertEqual(report(self.data), json.loads(self.summary))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            report({"guarded": self.data["guarded"]})

    def test_public_archive_omits_paths_ids_prompts_and_output_sequences(self):
        for data in self.data.values():
            self.assertNotIn("identity", data["manifest"]["header"])
            self.assertFalse({"stats_path", "path"} & data["options"].keys())
            for row in data["rows"]:
                for i, j in enumerate(row["requests"]):
                    self.assertEqual(j["request_id"], f"wave{row['wave']}.{i}")
                    self.assertNotIn("prompt", j)
                    self.assertNotIn("tokens", j)
            self.assertNotIn("cmpl-", json.dumps(data))

    def test_reject_cross_arm_and_rank_corruption(self):
        data = copy.deepcopy(self.data["pipeline"])
        with self.assertRaisesRegex(ValueError, "configuration"):
            summarize_arm("async", data)
        data["ranks"][1][0]["snapshot_page"] += 1
        with self.assertRaisesRegex(ValueError, "different rank offsets"):
            summarize_arm("pipeline", data)

    def test_scoring_boundary_and_wave_order(self):
        for arm in ARMS:
            data = self.data[arm]
            out = summarize_arm(arm, data)
            self.assertEqual(out["measured"]["requests"], 48)
            self.assertEqual(out["solo"]["requests"], 8)
            self.assertEqual(out["measured"]["reads"], sum(out["reads_per_record"].values()))
            self.assertEqual(out["measured"]["exact_diff"], len(out["changed_outputs"]))
            self.assertEqual(out["write_mib"], 142)
            self.assertEqual(out["multi_write_batches"], 1)
            self.assertEqual(sorted(w["batch_index"] for w in out["writes"]), [0, 1])
            self.assertEqual({w["wave"] for w in out["writes"]}, {25 if arm == "guarded" else 17})
            self.assertEqual({w["visit"] for w in out["writes"]}, {15 if arm == "guarded" else 7})
            self.assertEqual(len(out["probes"]), 8)
            self.assertGreaterEqual(out["measured"]["ttft_max_ms"], out["measured"]["ttft_p95_ms"])
