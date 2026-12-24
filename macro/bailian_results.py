"""Recompute the published Bailian serving comparisons from per-request records."""

import argparse
import json
from hashlib import sha256
from math import ceil, isclose
from pathlib import Path
from statistics import mean, median
from zipfile import Path as ZipPath, ZipFile

from macro.sharegpt_serving import (
    PUBLISHED_RESULTS, SERVING_METHODS, _matches_trace_request, audit, split_warmup, summarize,
)
from macro.serving_engine import GQA_NZ_LAYOUT


METRICS = ("ttft_p95_ms", "tokens_per_s", "response_p95_ms")
QWEN3_RESULTS = PUBLISHED_RESULTS.with_name("qwen3-8b+bailian-to-c")
QWEN3_METHODS = ("superload", "bidaw", "strata-io", "lmcache")


def compare(candidate, baseline):
    return {
        key: (1 if key == "tokens_per_s" else -1) * 100 * (candidate[key] / baseline[key] - 1)
        for key in METRICS
    }


def meets_targets(improvement):
    return (improvement["ttft_p95_ms"] >= 30 and improvement["tokens_per_s"] >= 30
            and improvement["response_p95_ms"] >= 0)


def audit_bailian_archive(archive, work):
    metadata = json.loads(archive.read("bailian-comparisons.json"))
    for name in ("public-serving-plan.json", "manifest.json", *(f"{method}.json" for method in SERVING_METHODS)):
        (work / name).write_bytes(archive.read(name))
    summary = audit(work)
    plan = json.loads((work / "public-serving-plan.json").read_bytes())
    expected = [
        {job["id"]: job for session in group for job in session["requests"]}
        for group in split_warmup(plan, summary["warmup_requests"])
    ]

    def audited_result(name, phase):
        result = json.loads(archive.read(name))
        if (result["phase"] != phase or not result["engine_config"]["async_scheduling"]
                or result["warmup_requests"] != summary["warmup_requests"]
                or result["verified_warmup_hbm_bytes"] <= 0):
            raise ValueError(f"{name}: invalid asynchronous replay")
        for section, jobs in zip(("warmup_trials", "trials"), expected, strict=True):
            (rows,) = result[section]
            if (len(rows) != len(jobs) or {row["case_id"] for row in rows} != jobs.keys()
                    or any(not _matches_trace_request(row, jobs[row["case_id"]]) for row in rows)):
                raise ValueError(f"{name}: requests differ from the trace")
        metrics = summarize(result["trials"], plan["max_output"])
        if metrics != result["metrics"]:
            raise ValueError(f"{name}: report does not match per-request data")
        return result, {key: metrics[key] for key in METRICS}

    pairs = []
    for setting in metadata["async_pairs"]:
        candidate, candidate_metrics = audited_result(setting["superload"], "superload")
        fifo, fifo_metrics = audited_result(setting["fifo"], "fifo")
        if candidate["engine_config"] != fifo["engine_config"]:
            raise ValueError(f"{setting['name']}: different engine configuration")
        improvement = compare(candidate_metrics, fifo_metrics)
        fifo_rows = {row["case_id"]: row for row in fifo["trials"][0]}
        rows = candidate["trials"][0]
        pairs.append({
            "setting": setting["name"],
            "engine_config": candidate["engine_config"],
            "superload": candidate_metrics,
            "fifo": fifo_metrics,
            "improvement_pct": improvement,
            "meets_targets": meets_targets(improvement),
            "stripe_repairs": sum(row["stripe_repaired_pages"] for row in rows),
            "first_token_matches": sum(row["first_token_id"] == fifo_rows[row["case_id"]]["first_token_id"]
                                       for row in rows),
            "complete_output_matches": sum(row["output_sha256"] == fifo_rows[row["case_id"]]["output_sha256"]
                                           for row in rows),
        })

    strongest_fifo = max(pairs, key=lambda pair: pair["fifo"]["tokens_per_s"])
    best_fifo = {key: (max if key == "tokens_per_s" else min)(pair["fifo"][key] for pair in pairs)
                 for key in METRICS}
    strongest_baselines = {
        key: (max if key == "tokens_per_s" else min)(best_fifo[key],
                                                     summary["superload_vs_best_baseline"][key]["baseline_value"])
        for key in METRICS
    }
    summary.update(
        workload="bailian-to-c",
        dataset_url=metadata["dataset_url"],
        async_scheduling_by_method={
            method: json.loads(archive.read(f"{method}.json"))["engine_config"]["async_scheduling"]
            for method in SERVING_METHODS
        },
        async_pairs=pairs,
        strongest_async_fifo_pair=strongest_fifo["setting"],
        strongest_baseline_by_metric=strongest_baselines,
        meets_reference_configuration_targets=summary["meets_superload_targets"],
        meets_superload_targets=any(meets_targets(compare(pair["superload"], strongest_baselines)) for pair in pairs),
    )
    return summary


def replay_cohort(rows):
    cohort = {
        row["case_id"]: (row["prompt_tokens"], row["output_tokens"], row["planned_arrival_ms"])
        for row in rows
    }
    if len(cohort) != len(rows):
        raise ValueError("duplicate request IDs")
    return cohort


def replay_metrics(rows, *, tail_percentile=95):
    ttft = [row["ttft_ms"] for row in rows]
    response = [row["finished_ms"] - row["arrival_ms"] for row in rows]
    elapsed_s = (max(row["finished_ms"] for row in rows) - min(row["arrival_ms"] for row in rows)) / 1000
    tail = ceil(tail_percentile * len(rows) / 100) - 1
    return {
        f"ttft_p{tail_percentile}_ms": sorted(ttft)[tail],
        "tokens_per_s": sum(row["output_tokens"] for row in rows) / elapsed_s,
        f"response_p{tail_percentile}_ms": sorted(response)[tail],
        "ttft_mean_ms": mean(ttft),
        "response_mean_ms": mean(response),
    }


def audit_matched_replays(runs, summary):
    reference_cohorts = reference_engine = None
    for method, published in summary["metrics"].items():
        data = json.loads((runs / published["source"]).read_bytes())
        (warmup,) = data["warmup_trials"]
        (timed,) = data["trials"]
        if (len(warmup), len(timed), sum(row["output_tokens"] for row in timed)) != (
            summary["warmup_requests"], summary["requests_per_replay"], summary["output_tokens"],
        ):
            raise ValueError(f"{method}: replay counts differ from the summary")
        cohorts = (replay_cohort(warmup), replay_cohort(timed))
        engine = data["engine_config"]
        if reference_cohorts is None:
            reference_cohorts, reference_engine = cohorts, engine
        if cohorts != reference_cohorts or engine != reference_engine:
            raise ValueError(f"{method}: replay cohort or engine configuration differs")
        if method == "vllm-ascend+lmcache" and data["kv_load_failure_policy"] != "fail":
            raise ValueError(f"{method}: unexpected KV load failure policy")
        metrics = replay_metrics(timed)
        for key, value in metrics.items():
            if not isclose(value, published[key], rel_tol=1e-12):
                raise ValueError(f"{method}: {key} differs from the published summary")
        print(method, json.dumps(metrics))


def audit_qwen3_replays(runs, summary):
    plan_bytes = (runs / "public-serving-plan.json").read_bytes()
    if sha256(plan_bytes).hexdigest() != summary["plan_sha256"]:
        raise ValueError("Qwen3 replay plan differs from the published plan")
    plan = json.loads(plan_bytes)
    expected = [
        {job["id"]: job for session in group for job in session["requests"]}
        for group in split_warmup(plan, summary["warmup_requests"])
    ]
    published_results = summary["results"]
    if published_results.keys() != set(QWEN3_METHODS):
        raise ValueError("Qwen3 replay requires all four published systems")
    reference = published_results["lmcache"]["resolved_engine_config"]
    shared = {key: value for key, value in reference.items() if key != "scheduler"}
    metrics_by_method = {}
    for method in QWEN3_METHODS:
        data = json.loads((runs / f"{method}.json").read_bytes())
        published = published_results[method]
        (warmup,) = data["warmup_trials"]
        (timed,) = data["trials"]
        for rows, jobs in zip((warmup, timed), expected, strict=True):
            if (replay_cohort(rows).keys() != jobs.keys()
                    or any(not _matches_trace_request(row, jobs[row["case_id"]]) for row in rows)):
                raise ValueError(f"{method}: requests differ from the published plan")
        if (len(warmup), len(timed), sum(row["output_tokens"] for row in timed)) != (
            summary["warmup_requests"], summary["timed_requests"], summary["generated_tokens_per_run"],
        ):
            raise ValueError(f"{method}: replay counts differ from the summary")
        actual = data["resolved_engine_config"]
        if (data["engine_config"]["kv_layout"] != GQA_NZ_LAYOUT or actual != published["resolved_engine_config"]
                or {key: value for key, value in actual.items() if key != "scheduler"} != shared):
            raise ValueError(f"{method}: NZ layout or engine configuration differs")
        metrics = replay_metrics(timed)
        metrics["ttft_p50_ms"] = median(row["ttft_ms"] for row in timed)
        metrics["requests_with_ttft_le_1s"] = sum(row["ttft_ms"] <= 1000 for row in timed)
        for key, value in metrics.items():
            if not isclose(value, published["metrics"][key], rel_tol=1e-12):
                raise ValueError(f"{method}: {key} differs from the published summary")
        metrics_by_method[method] = metrics
    return metrics_by_method


def main():
    parser = argparse.ArgumentParser(description="Verify the published four-system Bailian To-C replay")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="ZIP containing the recorded replays (default: published ZIP)")
    source.add_argument("--runs", type=Path, help="directory containing the original replays")
    parser.add_argument("--model", choices=("deepseek-v2-lite", "qwen3-8b"), default="deepseek-v2-lite")
    args = parser.parse_args()
    qwen3 = args.model == "qwen3-8b"
    directory = QWEN3_RESULTS if qwen3 else PUBLISHED_RESULTS
    summary = json.loads((directory / "summary.json").read_bytes())
    audit_replays = audit_qwen3_replays if qwen3 else audit_matched_replays
    if args.runs:
        result = audit_replays(args.runs, summary)
    else:
        with ZipFile(args.archive or directory / "matched-replays.zip") as archive:
            result = audit_replays(ZipPath(archive), summary)
    if qwen3:
        for method, metrics in result.items():
            print(method, json.dumps(metrics))


if __name__ == "__main__":
    main()
