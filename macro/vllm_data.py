"""Audit vLLM-Ascend results and recompute the published serving metrics."""

import json
import math
import tempfile
import zipfile
from pathlib import Path
from statistics import median


SHORT_BLOCKS = 6
LABELS = {"fifo": ("fifo", "fifo-reverse"), "superload": ("superload", "superload-reverse")}


def read_events(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    events = {row["request_id"]: row for row in rows}
    if len(events) != len(rows):
        raise ValueError(f"duplicate request IDs in {path.name}")
    return events


def load_event(events, request_id):
    matches = [event for key, event in events.items() if key == request_id or key.startswith(request_id + "-")]
    if len(matches) != 1:
        raise ValueError(f"{request_id} must have exactly one connector completion")
    return matches[0]


def summarize(trials):
    def p95(rows):
        values = sorted(row["ttft_ms"] for row in rows)
        return values[math.ceil(.95 * len(values)) - 1]

    rows = [row for trial in trials for row in trial]
    seconds = sum(trial_seconds(trial) for trial in trials)
    return {
        "ttft_p95_ms": p95(rows),
        "low_ttft_p95_ms": p95([row for row in rows if row["blocks"] <= SHORT_BLOCKS]),
        "high_ttft_p95_ms": p95([row for row in rows if row["blocks"] > SHORT_BLOCKS]),
        "output_tokens_per_s": sum(row["output_tokens"] for row in rows) / seconds,
        "requests_per_s": len(rows) / seconds,
    }


def trial_seconds(trial):
    return (max(row["finished_ms"] for row in trial) - min(row["arrival_ms"] for row in trial)) / 1000


def read(directory, labels=LABELS, *, record_output_mismatches=False):
    plan = json.loads((directory / "plan.json").read_bytes())
    manifest = json.loads((directory / "prefix-store" / "manifest.json").read_bytes())
    seed = json.loads((directory / "seed.json").read_bytes())
    requests = plan["requests"]
    page_bytes = manifest["page_bytes"]
    if page_bytes <= 0 or manifest["block_size"] != plan["block_size"]:
        raise ValueError("inconsistent persisted KV geometry")
    expected_blocks = {job["prefix_sha256"]: job["blocks"] for job in requests}
    if {key: value["blocks"] for key, value in manifest["prefixes"].items()} != expected_blocks:
        raise ValueError("persisted KV prefixes do not match the request plan")
    baseline = [(row["output_tokens"], row["output_sha256"]) for row in seed["requests"]]
    if len(baseline) != len(requests) or seed["phase"] != "seed":
        raise ValueError("invalid full-prefill baseline")
    runs = {}
    used = set()
    for policy, names in labels.items():
        trials = []
        for name in names:
            result = json.loads((directory / f"{name}.json").read_bytes())
            if (result["phase"], result["label"], result["io"], result["vllm_version"]) != (
                policy, name, seed["io"], seed["vllm_version"],
            ):
                raise ValueError(f"wrong run identity for {name}")
            events = read_events(directory / f"{name}-loads.jsonl")
            for trial in result["trials"]:
                output = [(row["output_tokens"], row["output_sha256"]) for row in trial]
                if [count for count, _ in output] != [count for count, _ in baseline]:
                    raise ValueError(f"{name} has different output lengths than full prefill")
                if output != baseline and not record_output_mismatches:
                    raise ValueError(f"{name} generated different tokens than full prefill")
                for job, row in zip(requests, trial):
                    request_id = row["request_id"]
                    blocks = job["blocks"]
                    event = load_event(events, request_id)
                    if (row["blocks"], row["planned_arrival_ms"], row["cached_tokens"], row["kv_bytes"]) != (
                        blocks, job["arrival_ms"], blocks * plan["block_size"], blocks * page_bytes,
                    ) or (event["blocks"], event["bytes"], event["ready_ms"]) != (
                        blocks, row["kv_bytes"], row["kv_ready_ms"],
                    ):
                        raise ValueError(f"{request_id} does not match the plan or connector record")
                    times = (row["arrival_ms"], row["ttft_ms"], row["finished_ms"], row["kv_ready_ms"])
                    if request_id in used or not all(isinstance(t, (int, float)) and math.isfinite(t) and t >= 0
                                                     for t in times):
                        raise ValueError(f"invalid or duplicate measurement: {request_id}")
                    if not 0 < row["ttft_ms"] <= row["finished_ms"] - row["arrival_ms"] + 1e-9:
                        raise ValueError(f"inconsistent first-token timing: {request_id}")
                    used.add(request_id)
                trials.append(trial)
        if not trials:
            raise ValueError(f"missing measurements for {policy}")
        runs[policy] = trials
    if len({len(trials) for trials in runs.values()}) != 1:
        raise ValueError("expected equal measured rounds for all methods")
    return {**plan, "page_bytes": page_bytes}, runs


def summarize_report(plan, runs):
    per_request = [
        {
            "arrival_ms": job["arrival_ms"],
            "mib": job["blocks"] * plan["page_bytes"] / (1 << 20),
            "group": "low" if job["blocks"] <= SHORT_BLOCKS else "high",
            "median_ttft_ms": {policy: median(trial[i]["ttft_ms"] for trial in trials) for policy, trials in runs.items()},
        }
        for i, job in enumerate(plan["requests"])
    ]
    return {
        "output_fingerprints_match_seed": True,
        "metrics": {policy: {"rounds": len(trials), "verified_requests": sum(map(len, trials)),
                             **summarize(trials)} for policy, trials in runs.items()},
        "per_request": per_request,
        "throughput_by_round": {
            policy: [sum(row["output_tokens"] for row in trial) / trial_seconds(trial) for trial in trials]
            for policy, trials in runs.items()
        },
    }


def read_chunk_comparison(archive):
    """Rebuild all four configurations from the matched serving measurements."""
    sizes = {"fifo": (2, None, None), "fixed": (2, None, None),
             "fixed8": (8, None, None), "variable": (8, 2, 28)}
    runs = {}
    configurations = {}
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        with zipfile.ZipFile(archive) as source:
            source.extractall(directory)
        for name, expected in sizes.items():
            labels = (name, name + "-reverse")
            for label in labels:
                data = json.loads((directory / f"{label}.json").read_bytes())
                config = data["reload_config"]
                actual = tuple(config[key] for key in ("chunk_pages", "first_chunk_pages", "tail_chunk_pages"))
                if actual != expected or config["buffer_pages"] != 28:
                    raise ValueError(f"wrong chunk sizes or buffer budget for {label}")
                configurations[name] = config
            if name == "fifo":
                continue
            plan, matched = read(directory, {"fifo": ("fifo", "fifo-reverse"), "superload": labels})
            runs["fifo"] = matched["fifo"]
            runs[name] = matched["superload"]
    report = summarize_report(plan, runs)
    report.update(
        date="2026-11-30", page_bytes=plan["page_bytes"],
        host_pool_bytes=3 * 28 * plan["page_bytes"], configurations=configurations,
        per_round={name: [summarize([trial]) for trial in trials] for name, trials in runs.items()},
    )
    return report


def variable_serving_report(report):
    """Use the matched FIFO and variable-chunk runs in the two-policy plots."""
    methods = {"fifo": "fifo", "superload": "variable"}
    return {
        "date": report["date"], "host_pool_bytes": report["host_pool_bytes"],
        "output_fingerprints_match_seed": report["output_fingerprints_match_seed"],
        "configurations": {name: report["configurations"][source] for name, source in methods.items()},
        "metrics": {name: report["metrics"][source] for name, source in methods.items()},
        "per_request": [
            {**row, "median_ttft_ms": {name: row["median_ttft_ms"][source]
                                       for name, source in methods.items()}}
            for row in report["per_request"]
        ],
        "throughput_by_round": {name: report["throughput_by_round"][source]
                                for name, source in methods.items()},
    }
