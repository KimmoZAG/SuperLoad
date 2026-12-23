"""Publish anonymized TP2 measurements and compare the five isolated runs."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean, median

from macro.qwen35_adaptive import ARMS, options, verify_config
from macro.qwen35_adaptive_results import audit
from macro.qwen35_pressure_results import client_id
from macro.qwen35_results import read, require


def export(root, arm):
    verify_config(root, arm)
    data = dict(rows=read(root / "trial.jsonl"), decisions=read(root / "trial.decisions.jsonl"),
                steps=read(root / "trial.steps.jsonl"),
                ranks=[read(root / f"trial.rank{i}.jsonl") for i in range(2)],
                manifest=json.loads((root / "trial.store/dynamic-index.json").read_bytes()))
    expected = audit(arm, **data)
    require(expected == json.loads((root / "summary.json").read_bytes()), "local/worker audit disagreement")
    aliases, internal = {}, {}
    for row in data["rows"]:
        for i, job in enumerate(row["requests"]):
            key = f"wave{row['wave']}.{i}"
            aliases[job["request_id"]] = key
            job["request_id"] = key

    def alias(request_id):
        client = request_id.rsplit("-", 2)[0]
        return internal.setdefault(request_id, f"{aliases[client]}-0-{len(internal)}")

    for log in [data["decisions"], *data["ranks"]]:
        for event in log:
            event["request_id"] = alias(event["request_id"])
    for step in data["steps"]:
        for k in ("reads", "writes"):
            step[k] = [alias(x) for x in step[k]]
    data["manifest"]["header"].pop("identity")
    require(audit(arm, **data) == expected, "redaction changed results")
    return dict(options=options(arm), **data)


def summarize_arm(arm, raw):
    require(raw["options"] == options(arm), "unknown configuration")
    data = {k: v for k, v in raw.items() if k != "options"}
    result = audit(arm, **data)
    rows = data["rows"]
    refs = {j["record"]: j for r in rows if r["phase"] == "control" for j in r["requests"]}
    events = [{client_id(e): e for e in log} for log in data["ranks"]]
    quotes = {client_id(e): e for e in data["decisions"]}
    measured = [r for r in rows if r["phase"] in ("burst", "hot")]
    items = [j for r in measured for j in r["requests"]]
    result["measured"]["ttft_median_ms"] = median(j["ttft_ms"] for j in items)
    result["measured"]["ttft_max_ms"] = max(j["ttft_ms"] for j in items)
    result["measured"]["by_phase"] = {}
    for phase in ("burst", "hot"):
        selection = [r for r in measured if r["phase"] == phase]
        result["measured"]["by_phase"][phase] = dict(
            waves=len(selection), output_tps=32*len(selection)/sum(r["elapsed_s"] for r in selection))
    visits, writes, changed, probes = {}, [], [], []
    batches = {k: i for step in data["steps"] for i, k in enumerate(step["writes"])}
    reads_per_record = {}
    volume = 0
    for r in measured:
        for j in r["requests"]:
            k, rid = j["record"], j["request_id"]
            visits[k] = visits.get(k, 0) + 1
            group = [log[rid] for log in events if rid in log]
            action = group[0]["event"] if group else "none"
            if action == "read":
                key = str(k)
                reads_per_record[key] = reads_per_record.get(key, 0) + 1
            if action == "write":
                volume += group[0]["bytes"]
                writes.append(dict(record=k, visit=visits[k], wave=r["wave"],
                                   batch_index=batches[group[0]["request_id"]], ttft_ms=j["ttft_ms"],
                                   write_ms=[e["write_ms"] for e in group],
                                   queue_ms=[e.get("queue_ms") for e in group],
                                   stage_ms=[e.get("stage_ms") for e in group],
                                   persist_ms=[e.get("persist_ms") for e in group]))
            if j["output_sha256"] != refs[k]["output_sha256"]:
                changed.append(dict(wave=r["wave"], record=k, action=action))
    baseline_errors, active_errors = [], []
    for r in rows:
        if r["phase"] != "solo":
            continue
        j, = r["requests"]
        rid = j["request_id"]
        q = quotes.get(rid)
        read_ms = (max(log[rid]["ready_ms"] for log in events)
                   if rid in events[0] and events[0][rid]["event"] == "read" else None)
        probes.append(dict(record=j["record"], service_ms=q["service_ms"] if q else None, ready_ms=read_ms))
        if read_ms is not None:
            baseline = raw["options"]["reload_profile"][str(q["tokens"])]["service_ms"]
            baseline_errors.append(abs(baseline - read_ms))
            active_errors.append(abs(q["service_ms"] - read_ms))
    result["solo"].update(static_mae_ms=mean(baseline_errors) if baseline_errors else None,
                          active_mae_ms=mean(active_errors) if active_errors else None)
    result.update(writes=writes, write_mib=volume / 1048576, changed_outputs=changed, probes=probes,
                  reads_per_record=reads_per_record)
    return result


def report(data):
    require(set(data) == set(ARMS), "incomplete trial")
    results = {arm: summarize_arm(arm, data[arm]) for arm in ARMS}
    for field in ("first_sha256", "output_sha256"):
        by_record = {}
        for arm in ARMS:
            for row in data[arm]["rows"]:
                if row["phase"] == "control":
                    for job in row["requests"]:
                        by_record.setdefault(job["record"], set()).add(job[field])
        results["control_variation_" + field] = sorted(k for k, v in by_record.items() if len(v) != 1)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export:
        runs = {k: export((args.export / k).resolve(), k) for k in ARMS}
        report(runs)
        raw = json.dumps(runs, separators=(",", ":"), allow_nan=False).encode()
        with args.archive.open("xb") as out:
            out.write(gzip.compress(raw, mtime=0))
    print(json.dumps(report(json.loads(gzip.decompress(args.archive.read_bytes()))), indent=2, allow_nan=False))
