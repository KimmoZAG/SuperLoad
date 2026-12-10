"""Recompute the published Bailian serving comparisons from per-request records."""

import json

from macro.sharegpt_serving import (
    SERVING_METHODS, _matches_trace_request, audit, split_warmup, summarize,
)


METRICS = ("ttft_p95_ms", "tokens_per_s", "response_p95_ms")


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
