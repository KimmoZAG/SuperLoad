"""Recompute paired scheduling, GDN snapshot and output diagnostics."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from macro.qwen35_dynamic_results import check_index
from macro.qwen35_mixed_audit import audit_run, export, trace
from macro.qwen35_mixed_replay import ARMS
from macro.qwen35_results import matches_for, p95, require
from macro.qwen35_write_digests import hashes


def records(rows):
    return [j for row in rows for j in row["requests"]]


def compare(jobs, references):
    refs = [references[j["record"]] for j in jobs]
    scores = matches_for(refs, jobs)
    diff = [j["record"] for j, ref in zip(jobs, refs) if j["output_sha256"] != ref["output_sha256"]]
    return dict(n=len(jobs), first=scores["first_sha256"], full=scores["output_sha256"], diff=diff)


def reference(rows, phase, rep=None, policy=None):
    group = [r for r in rows if (r["phase"], r.get("rep"), r.get("policy")) == (phase, rep, policy)]
    return {j["record"]: j for j in records(group)}


def timing(rows):
    jobs = records(rows)
    wall = sum(r["elapsed_s"] for r in rows)
    return dict(n=len(jobs), elapsed_s=wall, output_tps=16 * len(jobs) / wall,
                p95_ttft_ms=p95([j["ttft_ms"] for j in jobs]),
                p95_latency_ms=p95([j["latency_ms"] for j in jobs]))


def summarize_policy(run, policy, control, loads, stats, together, serial):
    rows = run["rows"]
    baseline = [reference(rows, "control", r, control) for r in (0, 1)]
    reloads = [reference(rows, "reload", r, policy) for r in (0, 1)]
    result = dict(control_repeat=compare(baseline[1].values(), baseline[0]),
                  reload_repeat=compare(reloads[1].values(), reloads[0]))
    result["passes"] = []
    selections = []
    for rep in (0, 1):
        selected = [i for i, r in enumerate(rows) if (r["phase"], r["policy"], r["rep"])
                    == ("reload", policy, rep)]
        selections.extend(selected)
        waves = [rows[i] for i in selected]
        jobs = records(waves)
        groups = {"read": [], "same_step": [], "same_wave_only": [], "no_read_wave": []}
        for row in waves:
            active = any(j["request_id"] in loads for j in row["requests"])
            for j in row["requests"]:
                rid = j["request_id"]
                kind = ("read" if rid in loads else "same_step" if rid in together else
                        "same_wave_only" if active else "no_read_wave")
                groups[kind].append(j)
        probe = reference(rows, "probe", rep, policy)
        require([k for k, j in probe.items() if j["request_id"] in loads] == [150],
                "target must be the only read")
        target = [probe[150]]
        result["passes"].append(dict(
            **timing(waves), paired=compare(jobs, baseline[rep]),
            shared_control=compare(jobs, reference(rows, "control", rep, "shared")),
            groups={k: compare(group, baseline[rep]) for k, group in groups.items()},
            probe=compare(target, baseline[rep]), probe_serial=compare(target, serial),
            read_serial=compare(groups["read"], serial)))
    result.update(timing([rows[i] for i in selections]))
    result["control"] = timing([r for r in rows if r["phase"] == "control" and r["policy"] == control])
    result["schedule"] = dict(sum((stats[i] for i in selections), Counter()))
    for field in ("steps", "mixed_state", "mixed_io", "extra_splits"):
        result["schedule"].setdefault(field, 0)
    result["by_group"] = {k: {f: sum(p["groups"][k][f] for p in result["passes"])
                              for f in ("n", "first", "full")} for k in groups}
    for f in ("first", "full"):
        result[f] = sum(p["paired"][f] for p in result["passes"])
    return result


def summary(data):
    entries, pages = check_index(data["manifest"], 128)
    jobs = data["jobs"]
    require([j["record"] for j in jobs] == list(range(129, 193)), "input order")
    for j in jobs:
        n, key = j["candidate_tokens"], j["prefix_sha256"]
        require(0 <= n < j["prompt_tokens"] and (not n and key is None or n and entries.get(key) == n),
                "incorrect candidate")
    seed = data["serial"]
    reads = audit_run(seed, jobs, entries, serial=True)
    base = reference(seed["rows"], "control")
    result = dict(pages_per_rank=pages, serial=dict(reads=len(reads)))
    for phase in ("populate", "reload", "control2"):
        result["serial"][phase] = compare(reference(seed["rows"], phase).values(), base)
    for name, policies in (("bench", ARMS), ("confirm", ("shared", "by_source"))):
        run = data[name]
        require(run["options"]["reload_costs"] == seed["options"]["reload_costs"],
                "cost calibration changed")
        loads = audit_run(run, jobs, entries, confirm=name == "confirm")
        stats, together = trace(run["rows"], run["steps"], loads)
        result[name] = {}
        for policy in policies:
            control = "shared" if name == "confirm" else policy
            result[name][policy] = summarize_policy(run, policy, control, loads, stats, together, base)
    return result


def snapshots(data, current, prior):
    entries, _ = check_index(data["manifest"], 128)
    require(entries.keys() == current.keys() == prior.keys(), "different snapshot keys")
    same = {}
    for name in ("sync", "async"):
        same[name] = {}
        for idx, stream in enumerate(("attention", "gdn")):
            same[name][stream] = [j["record"] for j in data["jobs"]
                                  if (key := j["prefix_sha256"]) and
                                  all(current[key][r][idx] == prior[key][name][r][idx]
                                      for r in (0, 1))]
    return same


def digest_store(folder):
    """Run after draining writes. Exclude page padding from both streams."""
    manifest = json.loads((folder / "dynamic-index.json").read_bytes())
    check_index(manifest, 128)
    return {e["key"]: [hashes(folder, e, r) for r in (0, 1)] for e in manifest["entries"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--export", type=Path, help="private input and log directory")
    parser.add_argument("--current", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--store", type=Path, help="derive --current from a drained TP2 store")
    args = parser.parse_args()
    if bool(args.current) != bool(args.prior):
        parser.error("provide both sets of digests")
    if args.store:
        if not args.current or args.current.exists():
            parser.error("--store requires a new --current file")
        with args.current.open("x", encoding="utf-8") as output:
            print(json.dumps(digest_store(args.store), indent=2, sort_keys=True), file=output)
    if args.export:
        data = export(args.export)
    else:
        data = json.loads(gzip.decompress(args.archive.read_bytes()))
    report = summary(data)
    if args.current:
        report["snapshot_matches"] = snapshots(data, json.loads(args.current.read_bytes()),
                                               json.loads(args.prior.read_bytes()))
    if args.export:
        args.archive.write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))
    print(json.dumps(report, indent=2))
