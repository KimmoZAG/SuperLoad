import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from macro.vllm_ascend import public_plan
from macro.sharegpt_serving import PUBLISHED_RESULTS, SERVING_METHODS, audit_archive
from macro.vllm_data import read, summarize_report


class VllmResultsTest(unittest.TestCase):
    def test_published_serving_summary_matches_archived_requests(self):
        archive_path = PUBLISHED_RESULTS / "measurements.zip"
        actual = audit_archive(archive_path)
        expected = json.loads((PUBLISHED_RESULTS / "summary.json").read_bytes())
        self.assertEqual(actual, expected)
        self.assertEqual(actual["requests_per_replay"], 213)
        self.assertEqual(actual["output_limit"], 256)
        with zipfile.ZipFile(archive_path) as archive:
            for method in SERVING_METHODS:
                result = json.loads(archive.read(f"{method}.json"))
                self.assertEqual(result["engine_config"], {"max_num_seqs": 64, "decode_graph": True})
            full = json.loads(archive.read("superload.json"))["reload_config"]
            self.assertEqual((full["chunk_pages"], full["min_chunk_pages"], full["short_chunk_pages"]), (8, 2, 6))
            self.assertTrue(full["parity_pairs"])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.requests = []
        seed = []
        prefixes = {}
        for index, blocks in enumerate((32, 3)):
            self.requests.append({"arrival_ms": index * 25, "blocks": blocks, "prefix_sha256": str(index)})
            seed.append({"output_tokens": 16, "output_sha256": str(index)})
            prefixes[str(index)] = {"blocks": blocks}
        self.write("plan.json", {"block_size": 128, "requests": self.requests})
        (self.directory / "prefix-store").mkdir()
        self.write("prefix-store/manifest.json", {"block_size": 128, "page_bytes": 1 << 20, "prefixes": prefixes})
        self.write("seed.json", {"phase": "seed", "io": "direct", "vllm_version": "0.23.0", "requests": seed})
        self.labels = {"fifo": ["fifo"], "superload": ["superload"]}
        for policy, latencies in (("fifo", (500, 650)), ("superload", (800, 300))):
            trial = []
            telemetry = []
            for i, (job, elapsed) in enumerate(zip(self.requests, latencies)):
                arrival = job["arrival_ms"]
                blocks = job["blocks"]
                request_id = f"{policy}-0-{i}"
                trial.append({**seed[i], "request_id": request_id, "blocks": blocks,
                              "planned_arrival_ms": arrival, "arrival_ms": arrival,
                              "ttft_ms": elapsed, "finished_ms": arrival + elapsed + 80,
                              "cached_tokens": blocks * 128, "kv_bytes": blocks << 20, "kv_ready_ms": 25})
                telemetry.append({"request_id": request_id + "-suffix", "blocks": blocks,
                                  "bytes": blocks << 20, "ready_ms": 25})
            self.write(f"{policy}.json", {"phase": policy, "label": policy, "io": "direct",
                                         "vllm_version": "0.23.0", "trials": [trial]})
            (self.directory / f"{policy}-loads.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in telemetry), encoding="utf-8",
            )

    def write(self, name, value):
        (self.directory / name).write_text(json.dumps(value), encoding="utf-8")

    def test_rebuilds_p95_and_individual_request_medians(self):
        plan, runs = read(self.directory, self.labels)
        report = summarize_report(plan, runs)
        self.assertEqual(report["metrics"]["superload"]["low_ttft_p95_ms"], 300)
        self.assertEqual(report["per_request"][0]["median_ttft_ms"], {"fifo": 500, "superload": 800})

    def test_rejects_disagreement_between_measurement_and_connector(self):
        path = self.directory / "fifo-loads.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows[0]["bytes"] -= 1
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "connector record"):
            read(self.directory, self.labels)

    def test_public_plan_contains_fingerprints_and_omits_prompt_tokens(self):
        request = {"arrival_ms": 0, "blocks": 1, "token_ids": [20, 30, 40]}
        plan = {"model": "/models/Qwen", "requests": [request]}
        receipt = public_plan(plan)
        self.assertEqual(receipt["model"], "Qwen")
        self.assertNotIn("token_ids", receipt["requests"][0])
        self.assertNotEqual(receipt, public_plan({**plan, "requests": [{**request, "token_ids": [20, 30, 41]}]}))
