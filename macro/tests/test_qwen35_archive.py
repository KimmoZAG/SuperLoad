import hashlib
import json
import unittest
from pathlib import Path

from macro.qwen35_margins import compare
from macro.qwen35_sweep import summarize


class TestQwen35Archive(unittest.TestCase):
    def test_rebuild_tp2_read_cache_report(self):
        root = Path(__file__).resolve().parents[1] / "results/qwen35-read-cache-2026-12-13"

        def read(name):
            return json.loads((root / (name + ".json")).read_bytes())

        raw = (root / "measurements.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), read("identity")["measurements_sha256"])
        data = json.loads(raw)
        self.assertEqual(summarize(data), read("summary"))
        self.assertEqual(compare(read("probes"), data), read("probe_summary"))
        for filename in ("probes", "measurements"):
            record = (root / (filename + ".json")).read_bytes()
            for key in (b'"tokens":', b'"token_ids":', b'"prompt":'):
                self.assertNotIn(key, record)
