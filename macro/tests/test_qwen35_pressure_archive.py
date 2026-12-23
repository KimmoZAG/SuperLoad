import gzip
import hashlib
import json
import unittest
from pathlib import Path

from macro.qwen35_pressure_results import audit, summary

ROOT = Path(__file__).resolve().parents[1] / "diagnostics" / "qwen35-pressure-20261222"


class ArchivedPressureTest(unittest.TestCase):
    def setUp(self):
        self.raw = (ROOT / "measurements.json.gz").read_bytes()
        self.data = json.loads(gzip.decompress(self.raw))
        self.run = self.data["pairs"]

    def test_statistics(self):
        recorded = json.loads((ROOT / "summary.json").read_bytes())
        self.assertEqual(hashlib.sha256(self.raw).hexdigest(), recorded["sha256"])
        computed = summary(self.data)
        self.assertEqual(computed, recorded["results"])
        self.assertEqual(computed["probe"]["probe"]["overwrites"], 7)
        self.assertEqual(computed["pairs"]["append"]["full_diff"], [178])
        self.assertFalse(computed["pairs"]["append"]["disagreements"][0]["read"])
        self.assertEqual(computed["profile"]["4096"]["reads"], 40)

    def test_cross_rank_page(self):
        self.run["ranks"][1][0]["snapshot_page"] += 1
        with self.assertRaisesRegex(ValueError, "different TP2 pages"):
            audit(self.run, self.data["plan"], False)

    def test_duplicated_client_and_control(self):
        self.run["rows"][1]["requests"][0]["request_id"] = self.run["rows"][0]["requests"][0]["request_id"]
        with self.assertRaisesRegex(ValueError, "bad client"):
            audit(self.run, self.data["plan"], False)

    def test_incomplete_steps(self):
        self.run["steps"].pop()
        with self.assertRaisesRegex(ValueError, "scheduled transfers"):
            audit(self.run, self.data["plan"], False)

    def test_unpublished_extent(self):
        self.run["manifests"]["queue"]["entries"][0]["key"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "final extent"):
            audit(self.run, self.data["plan"], False)

    def test_verified_load_is_required_for_serial(self):
        rank = self.data["probe"]["ranks"][1]
        next(e for e in rank if e["event"] == "read")["verified"] = False
        with self.assertRaisesRegex(ValueError, "invalid readback"):
            audit(self.data["probe"], self.data["plan"], True)
