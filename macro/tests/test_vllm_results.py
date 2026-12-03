import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from macro.vllm_ascend import public_plan
from macro.vllm_connector_comparison import audit as audit_connectors
from macro.vllm_data import read, read_chunk_comparison, summarize_report, variable_serving_report


class VllmResultsTest(unittest.TestCase):
    def test_published_five_method_first_token_comparison(self):
        release = Path(__file__).resolve().parents[2] / "macro/results/vllm-connectors-2026-12-01"
        with tempfile.TemporaryDirectory() as temporary, zipfile.ZipFile(release / "measurements.zip") as data:
            data.extractall(temporary)
            actual = audit_connectors(Path(temporary), include_fifo=True)
        published = json.loads((release / "summary.json").read_bytes())
        self.assertEqual(actual["per_request"], published["per_request"])
        for method, metrics in actual["metrics"].items():
            for key, value in metrics.items():
                self.assertAlmostEqual(value, published["metrics"][method][key], places=9)
        self.assertEqual(actual["warmup_device_bytes_verified"], published["warmup_device_bytes_verified"])
        self.assertEqual(actual["output_tokens_per_request"], 1)
        self.assertEqual(set(actual["metrics"]), {"fifo", "bidaw", "strata-io", "libra", "superload"})

    def test_six_method_audit_reports_output_mismatches_without_dropping_runs(self):
        release = Path(__file__).resolve().parents[2] / "macro/results/vllm-connectors-2026-12-01"
        with zipfile.ZipFile(release / "measurements.zip") as archive:
            archive.extractall(self.directory)
        for suffix in ("", "-reverse"):
            original, label = "fifo" + suffix, "chunk-rr" + suffix
            result = json.loads((self.directory / f"{original}.json").read_bytes())
            result.update(phase="chunk-rr", label=label)
            for trial in result["trials"]:
                for row in trial:
                    row["request_id"] = row["request_id"].replace(original, label, 1)
            if not suffix:
                result["trials"][0][0]["output_sha256"] = "different output"
                result["trials"][0][0]["first_token_id"] = -1
            self.write(f"{label}.json", result)
            events = (self.directory / f"{original}-loads.jsonl").read_text(encoding="utf-8")
            (self.directory / f"{label}-loads.jsonl").write_text(events.replace(original, label), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "generated different tokens"):
            audit_connectors(self.directory, include_rr=True)
        result = audit_connectors(self.directory, include_rr=True, record_output_mismatches=True)
        self.assertEqual(set(result["metrics"]), {"bidaw", "strata-io", "libra", "superload", "fifo", "chunk-rr"})
        self.assertEqual(result["metrics"]["chunk-rr"]["verified_requests"], 48)
        self.assertEqual(result["metrics"]["chunk-rr"]["first_token_matches"], 47)
        self.assertEqual(result["metrics"]["chunk-rr"]["full_sequence_matches"], 47)
        self.assertFalse(result["output_fingerprints_match_seed"])
        self.assertEqual(result["full_sequence_mismatches"]["chunk-rr"], ["chunk-rr-0-0"])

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

    def test_published_chunk_comparison_rebuilds_from_all_four_raw_configurations(self):
        directory = Path(__file__).resolve().parents[2] / "macro/results/vllm-variable-2026-11-30"
        report = read_chunk_comparison(directory / "measurements.zip")
        expected = json.loads((directory / "summary.json").read_bytes())
        self.assertEqual(set(report["metrics"]), {"fifo", "fixed", "fixed8", "variable"})
        self.assertEqual(report["host_pool_bytes"], 378 << 20)
        for name, metrics in report["metrics"].items():
            self.assertEqual(metrics["verified_requests"], 48)
            self.assertEqual(len(report["per_round"][name]), 6)
            for key in ("low_ttft_p95_ms", "high_ttft_p95_ms", "output_tokens_per_s"):
                self.assertAlmostEqual(metrics[key], expected["metrics"][name][key], places=8)

    def test_chunk_comparison_rejects_an_unmatched_buffer_budget(self):
        archive = Path(__file__).resolve().parents[2] / "macro/results/vllm-variable-2026-11-30/measurements.zip"
        changed = self.directory / "unmatched.zip"
        with zipfile.ZipFile(archive) as source, zipfile.ZipFile(changed, "w") as output:
            for name in source.namelist():
                content = source.read(name)
                if name == "variable.json":
                    data = json.loads(content)
                    data["reload_config"]["buffer_pages"] = 8
                    content = json.dumps(data).encode("utf-8")
                output.writestr(name, content)
        with self.assertRaisesRegex(ValueError, "buffer budget"):
            read_chunk_comparison(changed)

    def test_two_policy_plot_uses_variable_chunks_and_the_matched_fifo(self):
        archive = Path(__file__).resolve().parents[2] / "macro/results/vllm-variable-2026-11-30/measurements.zip"
        full = read_chunk_comparison(archive)
        report = variable_serving_report(full)
        self.assertEqual(report["metrics"]["fifo"], full["metrics"]["fifo"])
        self.assertEqual(report["metrics"]["superload"], full["metrics"]["variable"])
        self.assertEqual(report["throughput_by_round"]["superload"], full["throughput_by_round"]["variable"])
        for before, after in zip(full["per_request"], report["per_request"]):
            self.assertEqual(after["median_ttft_ms"], {"fifo": before["median_ttft_ms"]["fifo"],
                                                       "superload": before["median_ttft_ms"]["variable"]})
