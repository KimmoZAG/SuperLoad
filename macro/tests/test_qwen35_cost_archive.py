"""Check the published decision log without vLLM, NPU or any original inputs."""

import gzip
import hashlib
import json
import unittest
from pathlib import Path

from macro.qwen35_cost_results import summary

ROOT = Path(__file__).resolve().parents[1] / "diagnostics/qwen35-reload-cost-20261218"


class CostArchiveTest(unittest.TestCase):
    def test_trace_and_summary_are_consistent(self):
        archive = (ROOT / "measurements.json.gz").read_bytes()
        identity = json.loads((ROOT / "identity.json").read_bytes())
        self.assertEqual(hashlib.sha256(archive).hexdigest(), identity["archive_sha256"])
        raw = gzip.decompress(archive)
        self.assertNotIn(b'"prompt":', raw)
        self.assertNotIn(b'"tokens":[', raw.replace(b" ", b""))
        result = summary(json.loads(raw))
        self.assertEqual(result, json.loads((ROOT / "summary.json").read_bytes()))
        self.assertGreater(result["verified_reads"], 0)
        self.assertGreater(result["combined"]["cost"]["queue_declines"], 0)

    def test_missing_decision_and_unpaired_read_are_detected(self):
        data = json.loads(gzip.decompress((ROOT / "measurements.json.gz").read_bytes()))
        event = data["trial"]["decisions"].pop()
        with self.assertRaisesRegex(ValueError, "missing estimate"):
            summary(data)
        data["trial"]["decisions"].append(event)
        data["confirm"]["workers"][1].pop()
        with self.assertRaisesRegex(ValueError, "unpaired event"):
            summary(data)
