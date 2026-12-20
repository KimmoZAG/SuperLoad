import json
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from macro.bailian_results import replay_metrics
from macro.sharegpt_serving import (
    PUBLISHED_RESULTS, SERVING_METHODS, attach_loads, audit, audit_archive, public_plan, read_events, summarize,
)


class VllmResultsTest(unittest.TestCase):
    def test_trace_audit_checks_request_shape_and_counts_direct_pinned_staging_once(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            job = {"id": "trace-1", "trace_ordinal": 1, "arrival_ms": 50, "prompt_tokens": 129,
                   "output_tokens": 2, "trimmed_tokens": 0}
            warmup = {**job, "id": "trace-0", "trace_ordinal": 0, "arrival_ms": 0}
            plan = {"arrival_mode": "trace", "sessions": [{"requests": [warmup, job]}],
                    "max_context": 256, "max_output": 4, "session_rate": 1, "think_ms": 0,
                    "model": "DeepSeek-V2-Lite", "dataset": "production"}
            (work / "public-serving-plan.json").write_text(json.dumps(plan), encoding="utf-8")
            (work / "manifest.json").write_text('{"page_bytes": 4096}', encoding="utf-8")
            row = {"case_id": "trace-1", "prompt_tokens": 129, "output_tokens": 2, "planned_arrival_ms": 0,
                   "arrival_ms": 50, "finished_ms": 55, "ttft_ms": 2, "token_ms": [2, 5], "blocks": 1,
                   "kv_bytes": 4096, "storage_bytes": 4096, "cached_pages": 0, "recovered_pages": 0,
                   "first_token_id": 27, "output_sha256": "digest"}
            config = {"buffer_pages": 28, "buffer_count": 3, "cached_pages": [2]}
            for method in SERVING_METHODS:
                reload_config = config.copy()
                measured = row.copy()
                if method == "chunk-rr":
                    measured.update(ttft_ms=3, finished_ms=54, token_ms=[3, 4])
                if method == "superload":
                    reload_config.update(device_scatter_async=True, device_scatter_pages=8, register_staging=True)
                    measured.update(ttft_ms=1, finished_ms=53, token_ms=[1, 3])
                trials = [[measured]]
                run = {"phase": method, "reload_config": reload_config, "verified_warmup_hbm_bytes": 4096,
                       "engine_config": {"max_num_seqs": 32, "async_scheduling": method == "superload"},
                       "warmup_requests": 1, "warmup_trials": [[{**row, "case_id": "trace-0"}]],
                       "trials": trials, "metrics": summarize(trials, 4)}
                (work / f"{method}.json").write_text(json.dumps(run), encoding="utf-8")
            result = audit(work)
            self.assertEqual(result["requests_per_replay"], 1)
            comparisons = result["superload_vs_best_baseline"]
            self.assertEqual(comparisons["ttft_p95_ms"]["baseline"], "fifo")
            self.assertEqual(comparisons["ttft_p95_ms"]["improvement_pct"], 50)
            self.assertEqual(comparisons["tokens_per_s"]["baseline"], "chunk-rr")
            self.assertAlmostEqual(comparisons["tokens_per_s"]["improvement_pct"], 100 / 3)
            self.assertEqual(comparisons["response_p95_ms"]["improvement_pct"], 25)
            self.assertTrue(result["meets_superload_targets"])

            candidate = work / "superload.json"
            run = json.loads(candidate.read_bytes())
            variant = work / "superload-coalesced.json"
            variant.write_text(json.dumps(run), encoding="utf-8")
            self.assertEqual(audit(work, superload_label=variant.stem)["superload_label"], variant.stem)
            run["engine_config"]["max_num_seqs"] = 64
            variant.write_text(json.dumps(run), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different engine configuration"):
                audit(work, superload_label=variant.stem)
            run["engine_config"]["max_num_seqs"] = 32
            run["warmup_trials"][0][0]["output_tokens"] = 3
            variant.write_text(json.dumps(run), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "warm-up request differs from the trace"):
                audit(work, superload_label=variant.stem)

            run = json.loads(candidate.read_bytes())
            run["trials"][0][0]["planned_arrival_ms"] = 51
            candidate.write_text(json.dumps(run), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "request differs from the trace"):
                audit(work)

    def test_matched_replay_metrics_use_nearest_rank_and_actual_arrivals(self):
        rows = [
            {"arrival_ms": 100, "finished_ms": 120, "ttft_ms": 5, "output_tokens": 3},
            {"arrival_ms": 110, "finished_ms": 150, "ttft_ms": 10, "output_tokens": 2},
        ]
        self.assertEqual(replay_metrics(rows), {
            "ttft_p95_ms": 10,
            "tokens_per_s": 100,
            "response_p95_ms": 40,
            "ttft_mean_ms": 7.5,
            "response_mean_ms": 30,
        })

    def test_legacy_serving_archive_remains_auditable(self):
        archive_path = PUBLISHED_RESULTS / "measurements.zip"
        actual = audit_archive(archive_path)
        self.assertEqual((actual["sessions"], actual["warmup_requests"], actual["requests_per_replay"]),
                         (538, 129, 543))
        self.assertTrue(actual["meets_reference_configuration_targets"])
        self.assertFalse(actual["meets_superload_targets"])
        control = next(pair for pair in actual["async_pairs"] if pair["setting"] == actual["strongest_async_fifo_pair"])
        self.assertAlmostEqual(control["improvement_pct"]["ttft_p95_ms"], 30.197963875999946)
        self.assertAlmostEqual(control["improvement_pct"]["tokens_per_s"], 6.736371312667755)
        self.assertFalse(control["meets_targets"])
        with zipfile.ZipFile(archive_path) as archive:
            for method in SERVING_METHODS:
                result = json.loads(archive.read(f"{method}.json"))
                engine = result["engine_config"]
                self.assertEqual(engine.pop("async_scheduling"), method == "superload")
                self.assertEqual(engine, actual["engine_config"])
            full = json.loads(archive.read("superload.json"))["reload_config"]
            self.assertEqual((full["chunk_pages"], full["min_chunk_pages"], full["short_chunk_pages"]), (8, 2, 6))
            self.assertTrue(full["device_scatter_async"])
            self.assertTrue(full["byte_staging"])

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

    def test_native_reload_retries_keep_first_token_timeline_and_charge_all_reads(self):
        store = SimpleNamespace(page_bytes=4096, match=lambda _: SimpleNamespace(blocks=1))
        sessions = [{"requests": [{"id": "trace-1", "token_ids": [20, 30, 40]}]}]
        row = {"case_id": "trace-1", "request_id": "candidate", "client_submitted_ns": 1, "first_token_ns": 20}
        event = {"request_id": "candidate-engine-id", "blocks": 1, "bytes": 4096, "storage_bytes": 4096,
                 "cached_pages": 0, "recovered_pages": 0, "host_cache_ns": 0, "read_calls": 1,
                 "disk_ns": 2, "upload_ns": 3, "ready_ms": 5, "reload_submitted_ns": 5,
                 "hbm_ready_ns": 10, "worker_report_ns": 15}
        retry = {**event, "reload_submitted_ns": 25, "hbm_ready_ns": 30, "worker_report_ns": 35}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "loads.jsonl"
            path.write_text("\n".join(map(json.dumps, (event, retry))), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate request IDs"):
                read_events(path)
            attach_loads([row], read_events(path, track_retries=True), sessions, store,
                         device_prefix_cache=True, nz_prefix_reload=True)
        self.assertEqual(row["reload_attempts"], 2)
        self.assertEqual(row["read_calls"], 2)
        self.assertEqual(row["storage_bytes"], 8192)
        self.assertEqual(row["transferred_bytes"], 8192)
        self.assertEqual(row["reload_timeline_ms"]["reload"], 5e-6)

    def test_serving_rejects_inconsistent_connector_bytes(self):
        store = SimpleNamespace(page_bytes=4096, match=lambda _: SimpleNamespace(blocks=1))
        sessions = [{"requests": [{"id": "s0-t1", "token_ids": [20, 30, 40]}]}]
        rows = [{"case_id": "s0-t1", "request_id": "superload-s0-t1"}]
        events = {"superload-s0-t1-suffix": {"bytes": store.page_bytes - 1}}
        with self.assertRaisesRegex(RuntimeError, "incorrect KV reload"):
            attach_loads(rows, events, sessions, store)
