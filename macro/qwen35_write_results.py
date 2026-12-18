"""Audit cold writes, repeat reads and numerical controls for Qwen3.5 TP2."""

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from macro.qwen35_cost_results import client_id, decision_map
from macro.qwen35_dynamic_results import check_index, pairs
from macro.qwen35_results import matches_for, p95, read, require
from macro.qwen35_write_replay import waves
from superload.integrations.hybrid import PAGE
from superload.integrations.prefix_store import prefix_key
from superload.integrations.reload_cost import ReloadCosts


def export(root, jobs, names):
    by_record = {j["record"]: j["prompt"] for j in jobs}
    data = {"plan": [], "runs": {}}
    for record in range(129, 193):
        tokens = by_record[record]
        data["plan"].append(dict(record=record, sha256=prefix_key(tokens, len(tokens)),
                                 prompt_tokens=len(tokens)))
    for name in names:
        source = "verify" if name == "serial" else name
        cfg = json.loads((root / f"{source}.cfg").read_bytes())["kv_connector_extra_config"]
        cfg.pop("stats_path")
        store = Path(cfg.pop("path")).name
        manifest = json.loads((root / store / "dynamic-index.json").read_bytes())
        rows = read(root / f"{name}.jsonl")
        prompts = {j["request_id"]: by_record[j["record"]] for row in rows for j in row["requests"]}
        workers = [read(root / f"{source}.rank{rank}.jsonl") for rank in (0, 1)]
        decisions = read(root / f"{source}.decisions.jsonl")
        if source == "verify":
            require((root / "async.index.json").read_bytes() ==
                    (root / store / "dynamic-index.json").read_bytes(), "index changed after restart")
            other = "serial" if name == "verify" else "verify"
            others = {j["request_id"] for row in read(root / f"{other}.jsonl") for j in row["requests"]}
            require(others.isdisjoint(prompts), "reused verification ID")
            workers = [[e for e in events if client_id(e) not in others] for events in workers]
            decisions = [e for e in decisions if client_id(e) not in others]
        for events in workers:
            for e in events:
                e["prefix_sha256"] = prefix_key(prompts[client_id(e)], e["tokens"])
        data["runs"][name] = dict(config=cfg, manifest=manifest, rows=rows, workers=workers,
                                  decisions=decisions)
    return data


def audit(name, run, plan):
    cfg = run["config"]
    single = name == "serial"
    verify = name in ("verify", "serial")
    asynchronous = name in ("async", "stable")
    require(cfg["write_back"] is not verify and cfg["verify_load"] is verify
            and cfg["mode"] == "dynamic" and cfg["io"] == "direct"
            and cfg["reload_policy"] == "cost" and cfg["snapshot_stride"] == 128
            and cfg["dynamic_store_mib"] == 8192, "service configuration mismatch")
    require(cfg.get("write_min_tokens", 0) == (0 if name == "base" or verify else 4096)
            and cfg.get("async_write_mib", 0) == (256 if asynchronous else 0), "wrong write settings")
    entries, pages = check_index(run["manifest"], 128)
    require(run["manifest"]["header"]["identity"].endswith(":batch-invariant") == (name == "stable"),
            "numerical mode mismatch")
    events = pairs(run["workers"], verify)
    decisions = decision_map(run["decisions"], ReloadCosts(**cfg["reload_costs"]))
    ids = set()
    written = set()
    reads = set()
    if single:
        plan = [j for j in plan if j["prompt_tokens"] >= 4096 or j["record"] == 143]
    for row, (phase, wave, group) in zip(run["rows"], waves(plan, single, verify), strict=True):
        require(row["phase"] == phase and row["wave"] == wave and 0 < row["elapsed_s"] < math.inf,
                "unexpected replay order")
        for job, target in zip(row["requests"], group, strict=True):
            rid = job["request_id"]
            require(rid not in ids and job["output_count"] == 16 and
                    0 < job["ttft_ms"] <= job["latency_ms"] <= row["elapsed_s"] * 1000,
                    "bad timing or duplicate request")
            require(all(job[k] == v for k, v in target.items()), "input drift")
            ids.add(rid)
            quote = decisions.pop(rid, None)
            hit = events.pop((rid, "read"), None)
            save = events.pop((rid, "write"), None)
            if phase.startswith("control") or phase == "warmup":
                require(not (quote or hit or save), "salted request reached external cache")
            expected = quote["allocated_tokens"] if quote else 0
            require(bool(hit) == bool(expected), "missing read or incorrect bypass")
            if hit:
                e = hit[0]
                require(not save and e["request_id"] == quote["request_id"] and
                        entries.get(e["prefix_sha256"]) == e["tokens"] == expected
                        and expected < job["prompt_tokens"], "bad read")
                reads.add(e["prefix_sha256"])
            if save:
                e = save[0]
                digest = e["prefix_sha256"]
                require(not verify and digest not in written and entries.get(digest) == e["tokens"]
                        and cfg.get("write_min_tokens", 0) <= e["tokens"] <= job["prompt_tokens"],
                        "bad write or unpublished entry")
                written.add(digest)
                for rank in save:
                    require(("persist_ms" in rank) == asynchronous, "wrong persistence path")
                    if asynchronous:
                        parts = [rank[k] for k in ("stage_ms", "queue_ms", "persist_ms")]
                        require(min(parts) >= 0 and math.isclose(sum(parts), rank["write_ms"]),
                                "inconsistent staging time")
    require(not events and not decisions, "orphan worker event or scheduler decision")
    require(verify or written == set(entries), "committed writes do not cover the manifest")
    return dict(entries=len(entries), reused_entries=len(reads), mib_per_rank=pages)


def metrics(rows, events, controls):
    jobs = [j for r in rows for j in r["requests"]]
    elapsed = sum(r["elapsed_s"] for r in rows)
    batches = Counter()
    deviations = Counter()
    reads, writes = [], []
    for row in rows:
        active = any((j["request_id"], "read") in events for j in row["requests"])
        for j in row["requests"]:
            rid = j["request_id"]
            hit = events.get((rid, "read"))
            if hit:
                reads.append(hit[0])
            if saved := events.get((rid, "write")):
                writes.append(saved[0])
            group = "read" if hit else "peer" if active else "no_read"
            batches[group] += 1
            deviations[group] += j["output_sha256"] != controls[j["record"]]["output_sha256"]
    return dict(n=len(jobs), elapsed_s=elapsed, output_tps=sum(j["output_count"] for j in jobs)/elapsed,
                ttft_p95_ms=p95([j["ttft_ms"] for j in jobs]), reads=len(reads), writes=len(writes),
                read_mib=sum(e["bytes"] for e in reads)//PAGE,
                write_mib=sum(e["bytes"] for e in writes)//PAGE,
                matches=matches_for([controls[j["record"]] for j in jobs], jobs),
                observations=dict(batches), different_outputs=dict(deviations))


def summary(data):
    require([j["record"] for j in data["plan"]] == list(range(129, 193)), "unexpected inputs")
    result = {}
    common_costs = None
    for name, run in data["runs"].items():
        require(name in ("base", "async", "sync", "stable", "verify", "serial"), "unknown run")
        if name in ("verify", "serial"):
            require(run["manifest"] == data["runs"]["async"]["manifest"], "wrong restart index")
        if common_costs is None:
            common_costs = run["config"]["reload_costs"]
        require(common_costs == run["config"]["reload_costs"], "calibration changed")
        report = result[name] = audit(name, run, data["plan"])
        rows = run["rows"]
        events = pairs(run["workers"], name in ("verify", "serial"))
        controls = {j["record"]: j for r in rows if r["phase"] == "control" for j in r["requests"]}
        if name not in ("serial", "verify"):
            first, second = ([j for r in rows if r["phase"] == phase for j in r["requests"]]
                             for phase in ("repeat", "repeat2"))
            report["repeat_consistency"] = matches_for(first, second)
            if "async" in data["runs"]:
                reference = [j for r in data["runs"]["async"]["rows"] if r["phase"] == "control"
                             for j in r["requests"]]
                report["control_vs_async"] = matches_for(reference, list(controls.values()))
        report["phases"] = {}
        for key, selected in (("control", ["control"]), ("cold", ["cold"]),
                              ("first_repeat", ["repeat"]), ("second_repeat", ["repeat2"]),
                              ("repeat", ["repeat", "repeat2"]), ("control2", ["control2"]),
                              ("verify", ["verify"]), ("lifecycle", ["cold", "repeat", "repeat2"])):
            subset = [r for r in rows if r["phase"] in selected]
            if subset:
                report["phases"][key] = metrics(subset, events, controls)
        for key in ("stage_ms", "persist_ms", "write_ms"):
            values = [e[key] for rank in run["workers"] for e in rank if key in e]
            if values:
                report[key] = dict(median=median(values), p95=p95(values))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    args = parser.parse_args()
    print(json.dumps(summary(json.loads(gzip.decompress(args.measurements.read_bytes()))), indent=2))
