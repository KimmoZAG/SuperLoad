"""Recompute the published ShareGPT session-resumption results from raw replays."""

import json

from macro.sharegpt_serving import SERVING_METHODS, audit, summarize


def audit_resume(archive, directory):
    batches = sorted({name.partition("/")[0] for name in archive.namelist()
                      if name.endswith("/public-serving-plan.json")})
    replays = {method: [] for method in SERVING_METHODS}
    cohort_results = []
    configurations = []
    records = set()
    for batch in batches:
        work = directory / batch
        work.mkdir()
        raw = {}
        for name in ("public-serving-plan.json", "manifest.json", *(f"{method}.json" for method in SERVING_METHODS)):
            payload = archive.read(f"{batch}/{name}")
            (work / name).write_bytes(payload)
            raw[name] = json.loads(payload)
        plan = raw["public-serving-plan.json"]
        batch_records = {session["record"] for session in plan["sessions"]}
        if records & batch_records or any(len(session["requests"]) != 1 for session in plan["sessions"]):
            raise ValueError(f"{batch}: expected distinct restored sessions")
        records.update(batch_records)
        receipt = audit(work)
        configs = [raw[f"{method}.json"]["engine_config"] for method in SERVING_METHODS]
        if any(config != configs[0] for config in configs):
            raise ValueError(f"{batch}: different engine settings across methods")
        settings = raw["superload.json"]["reload_config"]
        if not settings.get("device_scatter_async") or not settings.get("device_scatter_library"):
            raise ValueError(f"{batch}: missing asynchronous AIV scatter")
        configurations.append({
            **{key: receipt[key] for key in (
                "model", "dataset", "context", "output_limit", "session_rate", "think_ms", "cache_pages", "page_bytes",
            )},
            "engine_config": configs[0],
        })
        for method in SERVING_METHODS:
            run = raw[f"{method}.json"]
            if not run["reload_config"].get("device_prefix_cache"):
                raise ValueError(f"{batch}: {method} did not enable device prefix caching")
            replays[method].extend(run["trials"])
        throughput = {method: metrics["tokens_per_s"] for method, metrics in receipt["metrics"].items()}
        best = max((method for method in SERVING_METHODS if method != "superload"), key=throughput.get)
        cohort_results.append({
            "batch": batch, "sessions": receipt["sessions"], "warmup_requests": receipt["warmup_requests"],
            "measured_requests": receipt["requests_per_replay"], "tokens_per_s": throughput,
            "best_baseline": best, "throughput_gain_pct": 100 * (throughput["superload"] / throughput[best] - 1),
        })
    config = configurations[0]
    if any(other != config for other in configurations):
        raise ValueError("inconsistent replay configuration across batches")
    metrics = {method: summarize(trials, config["output_limit"]) for method, trials in replays.items()}
    fifo = {row["case_id"]: row for trial in replays["fifo"] for row in trial}
    for method, trials in replays.items():
        rows = [row for trial in trials for row in trial]
        metrics[method].update(
            generated_tokens=sum(row["output_tokens"] for row in rows),
            upload_ns=sum(row.get("upload_ns", 0) for row in rows),
            first_token_matches_fifo=sum(row["first_token_id"] == fifo[row["case_id"]]["first_token_id"] for row in rows),
            complete_outputs_match_fifo=sum(row["output_sha256"] == fifo[row["case_id"]]["output_sha256"] for row in rows),
        )
    readback = json.loads(archive.read("verification.json"))
    mismatches = {row["case_id"]: row for trial in replays["superload"] for row in trial
                  if row["first_token_id"] != fifo[row["case_id"]]["first_token_id"]}
    if len(readback) != len(mismatches) or {row["case_id"] for row in readback} != mismatches.keys():
        raise ValueError("targeted HBM readback does not cover the first-token differences")
    for receipt in readback:
        case = receipt["case_id"]
        if (receipt["verified_device_bytes"] != mismatches[case]["kv_bytes"]
                or receipt["first_token_id"] != fifo[case]["first_token_id"]):
            raise ValueError(f"{case}: inconsistent HBM readback receipt")
    best = max((method for method in SERVING_METHODS if method != "superload"),
               key=lambda method: metrics[method]["tokens_per_s"])
    return {
        **config, "workload": "sharegpt-session-resume", "sessions": len(records),
        "warmup_requests": sum(batch["warmup_requests"] for batch in cohort_results),
        "measured_requests": len(fifo), "batches": cohort_results, "metrics": metrics,
        "best_throughput_baseline": best,
        "throughput_gain_pct": 100 * (metrics["superload"]["tokens_per_s"] / metrics[best]["tokens_per_s"] - 1),
        "targeted_hbm_readback": readback,
    }
