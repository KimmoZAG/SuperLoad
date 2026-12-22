import gzip
import hashlib
import json
import unittest
from pathlib import Path

from macro.qwen35_marginal_results import fit, summary


ROOT = Path(__file__).resolve().parents[1] / "diagnostics" / "qwen35-marginal-20261222"


class TestMarginal(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(gzip.decompress((ROOT / "measurements.json.gz").read_bytes()))

    def test_archive(self):
        info = json.loads((ROOT / "identity.json").read_bytes())
        for name, expected in info["files_sha256"].items():
            raw = (ROOT / name).read_bytes()
            if name.endswith(".json"):
                raw = raw.replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(raw).hexdigest(), expected)
        report = summary(self.data)
        self.assertEqual(report, json.loads((ROOT / "summary.json").read_bytes()))
        self.assertEqual(len(report["pairs"]), 32)
        self.assertTrue(all(p["first"] and p["exact"] for p in report["pairs"]))

    def test_validation_cannot_tune_fit(self):
        before = summary(self.data)
        self.data["rows"][-1]["ttft_ms"] = 1
        after = summary(self.data)
        self.assertNotEqual(before["validation"], after["validation"])
        for name in ("reload_profile", "write_profile"):
            self.assertEqual(before[name], after[name])
        with self.assertRaisesRegex(ValueError, "leakage"):
            fit(before["pairs"], [1])

    def test_negative_delta_cannot_fund_a_write(self):
        read, write = fit([dict(rep=0, delta_ms=-250, service_ms=200)], [50])
        self.assertEqual((read["saved_ms"], write["gain_ms"]), (0, 0))

    def test_rank_and_schedule_validation(self):
        self.data["ranks"][0][-1]["snapshot_page"] += 1
        with self.assertRaisesRegex(ValueError, "unmatched"):
            summary(self.data)
        self.data["rows"][1]["arm"] = "full"
        with self.assertRaisesRegex(ValueError, "schedule"):
            summary(self.data)

    def test_missing_or_extra_read(self):
        item = self.data["ranks"][1].pop()
        with self.assertRaisesRegex(ValueError, "unmatched"):
            summary(self.data)
        self.data["ranks"][1].extend([item, item])
        with self.assertRaisesRegex(ValueError, "extra"):
            summary(self.data)
