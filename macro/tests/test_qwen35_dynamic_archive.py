import hashlib
import json
import unittest
from pathlib import Path

from macro.qwen35_dynamic_control import summarize as control_summary
from macro.qwen35_dynamic_results import summarize

RESULTS = Path(__file__).resolve().parents[1] / "results/qwen35-dynamic-2026-12-13"


class TestPublishedDynamicReplay(unittest.TestCase):
    def test_public_digests_reproduce_the_summary_without_private_inputs(self):
        identity = json.loads((RESULTS / "identity.json").read_bytes())
        for name, target, analyze in [("measurements", "summary", summarize),
                                      ("control", "control_summary", control_summary)]:
            payload = (RESULTS / f"{name}.json").read_bytes()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), identity[f"{name}_sha256"])
            self.assertNotIn(b'"prompt":', payload)
            self.assertNotIn(b'"tokens":[', payload.replace(b" ", b""))
            expected = json.loads((RESULTS / f"{target}.json").read_bytes())
            self.assertEqual(analyze(json.loads(payload)), expected)
