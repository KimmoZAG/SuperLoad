"""Recompute the published Bailian serving comparisons from per-request records."""

import argparse
import json
from math import ceil, isclose
from pathlib import Path
from statistics import mean, median
from zipfile import Path as ZipPath, ZipFile

from superload.integrations.nz_stripes import NZ_STRIPE_TOKENS

from macro.sharegpt_serving import (
    PUBLISHED_RESULTS, SERVING_METHODS, _matches_trace_request, audit, split_warmup, summarize,
)


METRICS = ("ttft_p95_ms", "tokens_per_s", "response_p95_ms")
NATIVE_NZ_RESULTS = PUBLISHED_RESULTS.with_name("nz-native128-e2e-2026-12-15")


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


def replay_metrics(rows):
    ttft = [row["ttft_ms"] for row in rows]
    response = [row["finished_ms"] - row["arrival_ms"] for row in rows]
    elapsed_s = (max(row["finished_ms"] for row in rows) - min(row["arrival_ms"] for row in rows)) / 1000
    tail = ceil(.95 * len(rows)) - 1
    return {
        "ttft_p95_ms": sorted(ttft)[tail],
        "tokens_per_s": sum(row["output_tokens"] for row in rows) / elapsed_s,
        "response_p95_ms": sorted(response)[tail],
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


def audit_native_nz_replays(archive, summary):
    revision = archive.read("feature-revision").decode().strip()
    plan = json.loads(archive.read("replay/public-serving-plan.json"))
    manifest = json.loads(archive.read("replay/prefix-store/manifest.json"))
    if (revision != summary["revision"] or plan["model"] != summary["model"]
            or manifest["block_size"] != NZ_STRIPE_TOKENS
            or manifest["nz_stripe_tokens"] != NZ_STRIPE_TOKENS
            or summary["stripe_tokens"] != NZ_STRIPE_TOKENS
            or manifest["page_bytes"] != summary["stripe_bytes"] or "nz_prefix" in manifest):
        raise ValueError("measured revision, model or native NZ snapshot differs from the summary")
    counts = (summary["warmup_requests"], summary["measured_requests"])
    cohorts = [{row["id"]: row for session in group for row in session["requests"]}
               for group in split_warmup(plan, counts[0])]
    modes = ("full", "native")
    if summary["runs_per_mode"] != 1 or summary["measurements"].keys() != set(modes):
        raise ValueError("expected one matched replay per native NZ mode")

    rows_by_mode = {}
    measured = {}
    for mode in modes:
        result = json.loads(archive.read(f"replay/superload-nz-{mode}.json"))
        config = dict(result["reload_config"])
        config.pop("early_completion", None)
        if (result["nz_prefix_reuse"] != mode or config.pop("nz_prefix_reuse") != mode
                or not config.get("device_prefix_cache") or config != summary["reload_config"]
                or result["engine_config"] != summary["engine_config"]):
            raise ValueError(f"{mode}: replay configuration differs")
        (warmup,) = result["warmup_trials"]
        (timed,) = result["trials"]
        if (len(warmup), len(timed)) != counts or sum(row["output_tokens"] for row in timed) != summary["output_tokens"]:
            raise ValueError(f"{mode}: replay counts differ")
        for rows, jobs in zip((warmup, timed), cohorts, strict=True):
            if replay_cohort(rows).keys() != jobs.keys() or any(
                not _matches_trace_request(row, jobs[row["case_id"]]) for row in rows
            ):
                raise ValueError(f"{mode}: requests differ from the planned cohort")
        actual = replay_metrics(timed)
        fields = ("storage_bytes", "transferred_bytes", "hbm_prefix_bytes",
                  "shared_prefix_bytes", "reloaded_blocks", "cached_pages")
        actual.update({field: sum(row.get(field, 0) for row in timed) for field in fields})
        actual["reloaded_requests"] = sum(row.get("reloaded_blocks", 0) > 0 for row in timed)
        actual["warmup_verified_bytes"] = result["verified_warmup_hbm_bytes"]
        published = summary["measurements"][mode]
        if (actual["warmup_verified_bytes"] <= 0 or published.keys() != actual.keys()
                or any(not isclose(published[key], value, rel_tol=1e-12) for key, value in actual.items())):
            raise ValueError(f"{mode}: the published metrics differ from replay")
        rows_by_mode[mode] = {row["case_id"]: row for row in timed}
        measured[mode] = actual
        print(mode, json.dumps(actual))

    deltas = {key: 100 * (measured["native"][key] / measured["full"][key] - 1)
              for key in (*METRICS, "reloaded_blocks", "storage_bytes") if measured["full"][key]}
    published_deltas = summary["native_minus_full_percent"]
    if deltas.keys() != published_deltas.keys() or any(
        not isclose(value, published_deltas[key], rel_tol=1e-12, abs_tol=1e-12)
        for key, value in deltas.items()
    ):
        raise ValueError("published native NZ deltas differ from replay")

    pairs = [(full, rows_by_mode["native"][key]) for key, full in rows_by_mode["full"].items()]
    block_deltas = [native.get("reloaded_blocks", 0) - full.get("reloaded_blocks", 0) for full, native in pairs]
    paired = {
        "native_reloaded_fewer_stripes": sum(delta < 0 for delta in block_deltas),
        "native_reloaded_more_stripes": sum(delta > 0 for delta in block_deltas),
        "median_ttft_delta_ms": median(native["ttft_ms"] - full["ttft_ms"] for full, native in pairs),
    }
    if any(not isclose(value, summary["paired_requests"][key], rel_tol=1e-12) for key, value in paired.items()):
        raise ValueError("published paired request results differ from replay")


def main():
    parser = argparse.ArgumentParser(description="Verify published Bailian To-C replays")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="ZIP containing the recorded replays (default: published ZIP)")
    source.add_argument("--runs", type=Path, help="directory containing the original replays")
    parser.add_argument("--native-nz", action="store_true", help="verify the 128-token NZ mode comparison")
    args = parser.parse_args()
    if args.native_nz:
        if args.runs:
            parser.error("--native-nz expects a ZIP archive")
        summary = json.loads((NATIVE_NZ_RESULTS / "summary.json").read_bytes())
        with ZipFile(args.archive or NATIVE_NZ_RESULTS / "measurements.zip") as archive:
            audit_native_nz_replays(archive, summary)
        return
    summary = json.loads((PUBLISHED_RESULTS / "summary.json").read_bytes())
    if args.runs:
        audit_matched_replays(args.runs, summary)
    else:
        with ZipFile(args.archive or PUBLISHED_RESULTS / "matched-replays.zip") as archive:
            audit_matched_replays(ZipPath(archive), summary)


if __name__ == "__main__":
    main()
