"""Audit the Qwen3-8B Bailian To-C SSD reader sweep."""

import argparse
import json
import re
from hashlib import sha256
from math import ceil, isclose
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from macro.bailian_results import QWEN3_METHODS, replay_cohort, replay_metrics
from macro.sharegpt_serving import split_warmup


RESULTS = Path(__file__).with_name("results") / "qwen3-8B+bailian-to-c+adjust-ssd-worker"
WORKERS = (256, 64, 16, 4, 1024, 2048)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reader_config(archive, folder, data, system, workers):
    if system == "lmcache":
        args = data["server_args"]
        adapter = json.loads(args[args.index("--l2-adapter") + 1])
        log = archive.read(f"{folder}/server.log").decode("utf-8")
        active = re.findall(
            r"Created FS native L2 adapter:[^\n]*odirect=True[^\n]*num_read_workers=(\d+), "
            r"read_max_bytes_in_flight=(\d+)", log,
        )
        require(active == [(str(workers), str(adapter["read_max_bytes_in_flight"]))],
                f"{folder}: active LMCache reader settings differ")
        require(adapter.pop("num_read_workers") == workers
                and adapter["type"] == "fs_native" and adapter["use_odirect"]
                and data["ssd_offload_enabled"] and data["kv_role"] == "kv_consumer"
                and data["kv_load_failure_policy"] == "fail"
                and args[args.index("--l1-read-ttl-seconds") + 1] == "3600",
                f"{folder}: unexpected LMCache settings")
        return (adapter, data["snapshot"], data["kv_connector"],
                data["staging_budget_bytes"], data["lmcache_version"])
    reload = dict(data["reload_config"])
    require(reload.pop("read_workers") == workers, f"{folder}: wrong reader limit")
    return reload


def summarize(directory):
    summary = json.loads((directory / "summary.json").read_bytes())
    identity = json.loads((directory / "identity.json").read_bytes())
    archive_path = directory / "matched-replays.zip"
    require(sha256(archive_path.read_bytes()).hexdigest() == identity["archive_sha256"],
            "Replay archive digest differs")
    published = {(row["system"], row["ssd_read_workers"]): row for row in summary["runs"]}
    expected_keys = {(system, workers) for system in QWEN3_METHODS for workers in WORKERS}
    require(published.keys() == expected_keys and len(summary["runs"]) == len(expected_keys),
            "Expected exactly one replay per system and worker limit")

    with ZipFile(archive_path) as archive:
        plan_bytes = archive.read("public-serving-plan.json")
        require(sha256(plan_bytes).hexdigest() == identity["plan_sha256"] == summary["plan_sha256"],
                "Replay plan digest differs")
        plan = json.loads(plan_bytes)
        cohorts = [
            {job["id"]: (job["prompt_tokens"], job["output_tokens"], job["arrival_ms"])
             for session in group for job in session["requests"]}
            for group in split_warmup(plan, summary["warmup_requests"])
        ]
        require([len(group) for group in cohorts] == [129, 543], "Unexpected replay split")

        results = {}
        for system in QWEN3_METHODS:
            results[system] = {}
            for workers in WORKERS:
                prefix = "" if system == "superload" else f"{system}-"
                run = f"{prefix}workers-{workers}"
                folder = f"{run}/output" if system == "lmcache" else run
                require(archive.read(f"{run}/exit-status").strip() == b"0", f"{run}: replay failed")
                data = json.loads(archive.read(f"{folder}/{system}.json"))
                settings = reader_config(archive, folder, data, system, workers)
                resolved = dict(data["resolved_engine_config"])
                scheduler = resolved.pop("scheduler")
                reported = published[system, workers]
                require(resolved == summary["engine_config"] and scheduler == reported["scheduler"],
                        f"{run}: engine configuration differs")
                require(data["vllm_ascend_version"] == identity["vllm_ascend_version"],
                        f"{run}: vLLM-Ascend version differs")
                warmup, = data["warmup_trials"]
                timed, = data["trials"]
                require([replay_cohort(warmup), replay_cohort(timed)] == cohorts,
                        f"{run}: request IDs, arrival offsets or token counts differ")
                require(sum(row["output_tokens"] for row in timed) == summary["timed_output_tokens_per_run"],
                        f"{run}: unexpected generated token total")

                metrics = replay_metrics(timed)
                metrics["ttft_p50_ms"] = median(row["ttft_ms"] for row in timed)
                metrics["requests_with_ttft_le_1s"] = sum(row["ttft_ms"] <= 1000 for row in timed)
                if system != "lmcache":
                    reads = [row for row in timed if row["storage_bytes"] > 0]
                    ready = sorted(row["kv_ready_ms"] for row in reads)
                    require(bool(ready) and data["verified_warmup_hbm_bytes"] > 0,
                            f"{run}: missing SSD read or warmup verification")
                    metrics.update(ssd_requests=len(reads), ssd_bytes=sum(row["storage_bytes"] for row in reads),
                                   ssd_reload_ready_p95_ms=ready[ceil(.95 * len(ready)) - 1],
                                   warmup_verified_hbm_bytes=data["verified_warmup_hbm_bytes"])
                    if all("read_calls" in row for row in reads):
                        metrics["ssd_read_calls"] = sum(row["read_calls"] for row in reads)

                require(metrics.keys() == reported["metrics"].keys()
                        and all(isclose(value, reported["metrics"][key], rel_tol=1e-12)
                                for key, value in metrics.items()), f"{run}: reported metrics differ")
                if workers == 256:
                    baseline_settings = (settings, scheduler, data["engine_config"])
                    baseline_metrics = metrics
                    baseline_rows = {row["case_id"]: row for row in timed}
                require((settings, scheduler, data["engine_config"]) == baseline_settings,
                        f"{run}: settings other than the reader limit differ")
                for key, delta in reported["change_vs_256_pct"].items():
                    require(isclose(delta, 100 * (metrics[key] / baseline_metrics[key] - 1), abs_tol=1e-10),
                            f"{run}: reported delta differs for {key}")
                for key, count in reported["token_matches_vs_256"].items():
                    require(count == sum(row[key] == baseline_rows[row["case_id"]][key] for row in timed),
                            f"{run}: output match count differs for {key}")
                results[system][workers] = metrics
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=RESULTS)
    print(json.dumps(summarize(parser.parse_args().directory), indent=2))
