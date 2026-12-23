"""Validate and summarize paired comparison measurements without plotting dependencies."""

import hashlib
import json
import math
from collections import defaultdict
from itertools import product
from statistics import median

from superload.benchmark import COMPARISON_METHODS


# Archived runs use this order to reconstruct their randomized execution.
METHODS = ("fifo", "bidaw", "strata-io", "libra", "chunk-rr", "superload")
GAPS_MS = (0, 25)
PROFILES = {
    "buffered": ("buffered", "pageable"),
    "buffered-pinned": ("buffered", "pinned"),
    "direct": ("direct", "pageable"),
}


def p95(values):
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def methods_for(run):
    if run.get("schema", 3) == 3:
        return METHODS
    configs = run.get("method_configs", {})
    bidaw, superload = (configs.get(name, {}) for name in ("bidaw", "superload"))
    if (run["schema"] != 4 or bidaw.get("policy") != "full" or bidaw.get("history") != "synthetic"
            or superload.get("policy") != "parity" or bidaw.get("cache_pages", 0) <= 0
            or bidaw["cache_pages"] != superload.get("cache_pages")):
        raise ValueError("unknown comparison methods or cache configuration")
    if "methods" in run:
        if (tuple(run["methods"]) != COMPARISON_METHODS
                or set(configs) != set(COMPARISON_METHODS) - {"fifo"}):
            raise ValueError("invalid comparison method roster")
        methods = COMPARISON_METHODS
    elif "chunk-rr" not in configs:
        return tuple(method for method in METHODS if method != "chunk-rr")
    else:
        methods = METHODS
    if (run.get("chunk_blocks", 0) <= 0
            or configs["chunk-rr"] != {"policy": "round-robin", "chunk_blocks": run["chunk_blocks"]}):
        raise ValueError("invalid Round Robin configuration")
    return methods


def verify_bytes(item, blocks, page_bytes, method, run):
    strata = method == "strata-io" and run.get("method_configs", {}).get(method, {}).get("policy") == "strata"
    cached = item.get("cached_pages", 0) if run["schema"] == 4 and (method == "bidaw" or strata) else 0
    recovered = item.get("recovered_pages", 0) if run["schema"] == 4 and method == "superload" else 0
    amount = blocks * page_bytes
    if (item["pages"] != blocks or item["hbm_bytes"] != amount or item["storage_bytes"] < 0
            or item.get("cached_pages", 0) != cached or item.get("recovered_pages", 0) != recovered
            or min(cached, recovered) < 0 or item["storage_bytes"] + (cached + recovered) * page_bytes != amount):
        raise ValueError(f"mismatched storage/HBM bytes for {method}")


def read(directory, *, workload="tool-agent-comparison"):
    payload = (directory / "plan.json").read_bytes()
    plan = json.loads(payload)
    digest = hashlib.sha256(payload).hexdigest()
    if plan["schema"] != 1 or plan["workload"] != workload or not plan["pairs"]:
        raise ValueError("invalid comparison plan")

    measurements = {}
    buffered = json.loads((directory / "buffered.json").read_bytes())
    for name, (mode, host) in PROFILES.items():
        separate = directory / f"{name}.json"
        if name == "buffered" or (name == "buffered-pinned" and not separate.exists()):
            run = buffered
        else:
            run = json.loads(separate.read_bytes())
        methods = methods_for(run)
        identity = (run["backend"], run["profile"], run["io"], run["plan_sha256"])
        if identity != ("ascend", workload, mode, digest):
            raise ValueError(f"wrong comparison identity or plan hash for {name}")
        if mode == "buffered" and run["host_buffers"] == ["pageable", "pinned"]:
            run = {**run, "host_buffers": [host],
                   "trials": [[row for row in trial if row["host_buffer"] == host] for trial in run["trials"]]}
        if run["host_buffers"] != [host]:
            raise ValueError(f"unexpected host buffer configuration for {name}")
        selected = run["pairs"]
        if (not selected or selected != sorted(set(selected))
                or not 0 <= selected[0] <= selected[-1] < len(plan["pairs"])):
            raise ValueError(f"invalid pair indices for {name}")
        if not run["trials"] or run["chunk_blocks"] <= 0:
            raise ValueError(f"empty trials or invalid chunk size for {name}")
        expected = set(product(selected, GAPS_MS, methods))
        for trial_idx, trial in enumerate(run["trials"]):
            actual = {(row["pair"], row["gap_ms"], row["method"]) for row in trial}
            if len(trial) != len(expected) or actual != expected:
                raise ValueError(f"incomplete matched conditions for {name} trial {trial_idx + 1}")
            for row in trial:
                pair = plan["pairs"][row["pair"]]
                verified = sum(min(2, len(pair[role])) for role in ("small", "large"))
                if row["host_buffer"] != host or row["verified_blocks"] != verified:
                    raise ValueError(f"incomplete HBM verification or wrong buffer for {name}/{row['method']}")
                if set(row["requests"]) != {"small", "large"} or not 0 < row["elapsed_ms"] < math.inf:
                    raise ValueError(f"incomplete pair for {name}/{row['method']}")
                for role, item in row["requests"].items():
                    verify_bytes(item, len(pair[role]), plan["page_bytes"], row["method"], run)
                    times = [item[k] for k in ("queue_ms", "ready_ms", "service_ms", "disk_ns", "h2d_ns")]
                    if not all(math.isfinite(value) and value >= 0 for value in times):
                        raise ValueError(f"invalid latency for {name}/{row['method']}/{role}")
                    if item["ready_ms"] + 1e-6 < item["queue_ms"] + item["service_ms"]:
                        raise ValueError(f"inconsistent latency for {name}/{row['method']}/{role}")
        measurements[name] = run
    if (len({(tuple(run["pairs"]), len(run["trials"]), run["storage"], run["schema"], methods_for(run))
             for run in measurements.values()}) != 1
            or any(run.get("method_configs") != buffered.get("method_configs") for run in measurements.values())):
        raise ValueError("comparison profiles must use the same pairs, repetitions and storage")
    return plan, measurements


def summarize(plan, runs, *, include_methods=None):
    metadata = ("trace_sha256", "page_bytes", "source", "trace_file", "window_ms",
                "warmup_windows", "requests", "counts", "max_high_reload_bytes")
    result = {key: plan[key] for key in metadata if key in plan}
    result["measurements"] = {}
    for mode, run in runs.items():
        methods = methods_for(run)
        if include_methods is not None:
            methods = tuple(method for method in methods if method in include_methods)
        values = defaultdict(lambda: defaultdict(list))
        for trial in run["trials"]:
            indexed = {(row["gap_ms"], row["method"], row["pair"]): row for row in trial}
            for gap, method in product(GAPS_MS, methods):
                rows = [indexed[gap, method, i] for i in run["pairs"]]
                small = [row["requests"]["small"] for row in rows]
                large = [row["requests"]["large"] for row in rows]
                fifo = [indexed[gap, "fifo", i]["requests"]["small"] for i in run["pairs"]]
                metrics = values[gap, method]
                metrics["small_p95"].append(p95([r["ready_ms"] for r in small]))
                metrics["large_p95"].append(p95([r["ready_ms"] for r in large]))
                metrics["small_queue_p95"].append(p95([r["queue_ms"] for r in small]))
                metrics["paired_small_delta_ms"].append(median(
                    r["ready_ms"] - control["ready_ms"] for r, control in zip(small, fifo)
                ))
                total_gib = sum(r["hbm_bytes"] for r in small + large) / (1 << 30)
                metrics["gib_s"].append(total_gib / (sum(row["elapsed_ms"] for row in rows) / 1000))
                metrics["read_calls"].append(sum(r["read_calls"] for r in small + large) / len(rows))
                metrics["large_overlap_ms"].append(median(r.get("pipeline_overlap_ns", 0) for r in large) / 1e6)
        result["measurements"][mode] = {
            "pairs": len(run["pairs"]), "repeat": len(run["trials"]), "chunk_blocks": run["chunk_blocks"],
            "storage": run["storage"], "superload_memory": run["superload_memory"][run["host_buffers"][0]],
            "gaps": {
                gap: {
                    method: {key: {"median": median(samples), "trials": samples}
                             for key, samples in values[gap, method].items()}
                    for method in methods
                }
                for gap in GAPS_MS
            },
        }
        if "method_configs" in run:
            result["measurements"][mode]["method_configs"] = {
                method: config for method, config in run["method_configs"].items()
                if include_methods is None or method in include_methods
            }
    return result


def compare_with_controls(summary):
    """Compare each metric with the strongest control under the same conditions."""
    scores = []
    for profile, measured in summary["measurements"].items():
        for gap, methods in measured["gaps"].items():
            for metric, best in (("small_p95", min), ("large_p95", min), ("gib_s", max)):
                control, value = best(
                    ((name, row[metric]["median"]) for name, row in methods.items() if name != "superload"),
                    key=lambda item: item[1],
                )
                candidate = methods["superload"][metric]["median"]
                scores.append({"profile": profile, "gap_ms": gap, "metric": metric, "control": control,
                               "control_value": value, "superload": candidate,
                               "wins": candidate != value and best(candidate, value) == candidate})
    return scores
