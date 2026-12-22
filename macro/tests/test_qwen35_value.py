import gzip
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

from macro.qwen35_value import SLOTS, schedule, settings
from macro.qwen35_value_results import summary


ROOT = Path(__file__).resolve().parents[1] / "diagnostics" / "qwen35-value-20261222"


class TestValue(unittest.TestCase):
    def setUp(self):
        self.run = json.loads(gzip.decompress((ROOT / "measurements.json.gz").read_bytes()))

    def test_balanced_waves(self):
        groups = [r for r in schedule() if r[0] in ("burst", "hot")]
        self.assertEqual(len(groups), 72)
        for start in range(0, len(groups), 3):
            wave = groups[start:start + 3]
            self.assertEqual({s for _, s, _ in wave}, set(SLOTS))
            self.assertEqual(len({k for _, _, k in wave}), 1)
        for position in range(3):
            self.assertEqual(Counter(arm for _, arm, _ in groups[position::3]),
                             {arm: 8 for arm in SLOTS})

    def test_same_costs_and_independent_gates(self):
        fixed, measured, guarded = [settings(name, self.run["profile"]) for name in SLOTS]
        self.assertEqual(guarded.pop("write_profile"), self.run["profile"]["write_profile"])
        self.assertEqual(measured, guarded)
        self.assertEqual(measured.pop("reload_profile"), self.run["profile"]["reload_profile"])
        self.assertEqual(fixed, measured)
        self.assertEqual(fixed["eviction"], "lru")

    def test_wrong_fit_or_unauthorized_quota(self):
        self.run["profile"]["write_profile"]["4096"]["gain_ms"] += 20
        with self.assertRaisesRegex(ValueError, "calibration"):
            summary(self.run)

    def test_reject_quote_from_other_arm(self):
        self.run["decisions"][0]["service_ms"] += 1
        with self.assertRaisesRegex(ValueError, "quote"):
            summary(self.run)

    def test_wrong_physical_partition(self):
        for log in self.run["ranks"]:
            log[0]["snapshot_page"] = 0
        with self.assertRaisesRegex(ValueError, "partition"):
            summary(self.run)

    def test_recorded_summary_and_files(self):
        info = json.loads((ROOT / "identity.json").read_bytes())
        for name, expected in info["files_sha256"].items():
            raw = (ROOT / name).read_bytes()
            if name.endswith(".json"):
                raw = raw.replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(raw).hexdigest(), expected)
        report = summary(self.run)
        self.assertEqual(report, json.loads((ROOT / "summary.json").read_bytes()))
        self.assertEqual(report["arms"]["guarded"]["burst"]["writes"], 0)
        self.assertTrue(report["guarded_write_visits"])
        for arm in report["arms"].values():
            self.assertEqual(arm["requests"], 48)
            self.assertEqual(arm["reads"], arm["burst"]["reads"] + arm["hot"]["reads"])
            self.assertLessEqual(arm["unused_writes"], arm["writes"])
