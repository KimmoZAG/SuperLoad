import json
import unittest
import zipfile
from types import SimpleNamespace

from macro.sharegpt_serving import PUBLISHED_RESULTS, SERVING_METHODS, attach_loads, audit_archive, public_plan


class VllmResultsTest(unittest.TestCase):
    def test_published_serving_summary_matches_archived_requests(self):
        archive_path = PUBLISHED_RESULTS / "measurements.zip"
        actual = audit_archive(archive_path)
        expected = json.loads((PUBLISHED_RESULTS / "summary.json").read_bytes())
        self.assertEqual(actual, expected)
        self.assertEqual((actual["sessions"], actual["warmup_requests"], actual["measured_requests"]), (120, 24, 96))
        self.assertEqual(actual["output_limit"], 16)
        self.assertEqual(actual["best_throughput_baseline"], "fifo")
        self.assertAlmostEqual(actual["throughput_gain_pct"], 66.15392616270877)
        with zipfile.ZipFile(archive_path) as archive:
            for method in SERVING_METHODS:
                result = json.loads(archive.read(f"batch-01/{method}.json"))
                self.assertEqual(result["engine_config"], actual["engine_config"])
            full = json.loads(archive.read("batch-01/superload.json"))["reload_config"]
            self.assertEqual((full["chunk_pages"], full["min_chunk_pages"], full["short_chunk_pages"]), (16, 2, 6))
            self.assertTrue(full["device_scatter_async"])

    def test_public_plan_omits_input_and_seed_tokens(self):
        plan = {
            "model": "/models/Qwen",
            "seed_prompts": [{"blocks": 1, "token_ids": [20, 30]}],
            "sessions": [{"requests": [{"id": "s0-t1", "blocks": 1, "token_ids": [20, 30, 40]}]}],
        }
        receipt = public_plan(plan)
        self.assertNotIn("seed_prompts", receipt)
        self.assertEqual((receipt["seed_prefixes"], receipt["seed_pages"]), (1, 1))
        self.assertEqual(receipt["sessions"][0]["requests"], [{"id": "s0-t1", "blocks": 1, "prompt_tokens": 3}])

    def test_serving_rejects_inconsistent_connector_bytes(self):
        store = SimpleNamespace(page_bytes=4096, match=lambda _: SimpleNamespace(blocks=1))
        sessions = [{"requests": [{"id": "s0-t1", "token_ids": [20, 30, 40]}]}]
        rows = [{"case_id": "s0-t1", "request_id": "superload-s0-t1"}]
        events = {"superload-s0-t1-suffix": {"bytes": store.page_bytes - 1}}
        with self.assertRaisesRegex(RuntimeError, "incorrect KV reload"):
            attach_loads(rows, events, sessions, store)
