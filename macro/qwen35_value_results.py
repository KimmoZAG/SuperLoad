"""Validate three LRU partitions and separate short-burst from hot-pair wall times."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from macro.qwen35_pressure_results import audit, client_id, timeline
from macro.qwen35_pressure_replay import inputs
from macro.qwen35_results import read, require
from macro.qwen35_value import SLOTS
from superload.integrations.prefix_store import prefix_key

PRIOR = Path(__file__).parent / "diagnostics/qwen35-pressure-20261222/measurements.json.gz"
PRIOR_SHA = "25553bfbb7b25888267ea4ea1fec7a855cdd95e1f1fe8e7f7c396bac409bb568"
PROFILE_SHA = "8f74f9edbfd1e088fa8cdcdfd4e57c0e78165c455682efdb681658fdbbc01e42"


def plans():
    raw = PRIOR.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PRIOR_SHA, "wrong input reference")
    return json.loads(gzip.decompress(raw))["plan"]


def export(root, directory):
    plan = plans()
    for k, j in inputs(directory).items():
        aliases = [int(key) for key, p in plan.items() if len(j["prompt"]) >= p["tokens"]
                   and prefix_key(j["prompt"], p["tokens"]) == p["prefix"]]
        require(aliases == [k], "shared candidate prefix")
    cfg = json.loads((root / "value.cfg").read_bytes())["kv_connector_extra_config"]
    del cfg["path"], cfg["stats_path"]
    rows = read(root / "value.jsonl")
    jobs = {j["request_id"]: j["record"] for row in rows for j in row["requests"]}
    ranks = [read(root / f"value.rank{i}.jsonl") for i in range(2)]
    for events in ranks:
        for e in events:
            e["prefix_sha256"] = plan[str(jobs[client_id(e)])]["prefix"]
    manifests = {k: json.loads((root / "value.store" / k / "dynamic-index.json").read_bytes())
                 for k in SLOTS}
    return dict(config=cfg, rows=rows, ranks=ranks, manifests=manifests,
                decisions=read(root / "value.decisions.jsonl"), steps=read(root / "value.steps.jsonl"),
                profile=json.loads((root / "value.profile.json").read_bytes()))


def summary(run):
    plan = plans()
    profile = run["profile"]
    raw = (json.dumps(profile, indent=2) + "\n").encode()
    require(hashlib.sha256(raw).hexdigest() == PROFILE_SHA, "unverified calibration")
    data = audit(run, plan, False, trial=profile)
    jobs = {j["request_id"]: (r["arm"], j) for r in run["rows"] for j in r["requests"]}
    _, readers, _ = timeline(run["ranks"][0], jobs, plan, False)
    used = set(readers.values())
    predictions = {client_id(e): e["service_ms"] + e["queue_ms"]
                   for e in run["decisions"] if e["reload"]}
    ready = {}
    for log in run["ranks"]:
        for e in log:
            if e["event"] == "read":
                rid = client_id(e)
                ready[rid] = max(ready.get(rid, 0), e["ready_ms"])
    events = {client_id(e): e["event"] for e in run["ranks"][0]}
    # Export checks the pinned inputs for shared boundaries, so each request
    # increments exactly one of these eight candidate counters.
    counts = {}
    writes = []
    for row in run["rows"]:
        if row["arm"] != "early":
            continue
        for j in row["requests"]:
            k = j["record"]
            previous = counts.get(k, 0)
            counts[k] = previous + 1
            if events.get(j["request_id"]) == "write":
                p = profile["write_profile"][str(plan[str(k)]["tokens"])]
                require(min(previous, p["max_hits"]) * p["gain_ms"] > p["write_ms"],
                        "premature guarded write")
                writes.append([k, previous + 1])
    result = dict(guarded_write_visits=writes, controls=data.pop("control2"), arms={})
    for slot, arm in SLOTS.items():
        item = data[slot]
        unused = [e for e in run["ranks"][0] if e["event"] == "write"
                  and jobs[client_id(e)][0] == slot and client_id(e) not in used]
        item["unused_writes"] = len(unused)
        item["unused_mib"] = sum(e["bytes"] // (1024 * 1024) for e in unused)
        errors = [abs(predictions[k] - ready[k]) for k in ready if jobs[k][0] == slot]
        item["ready_mae_ms"] = math.fsum(errors) / len(errors) if errors else None
        for phase in ("burst", "hot"):
            waves = [r for r in run["rows"] if r["arm"] == slot and r["phase"] == phase]
            wall = math.fsum(r["elapsed_s"] for r in waves)
            ids = [j["request_id"] for r in waves for j in r["requests"]]
            item[phase] = dict(waves=len(waves), elapsed_s=wall, output_tps=16 * len(ids) / wall,
                               writes=sum(events.get(i) == "write" for i in ids),
                               reads=sum(events.get(i) == "read" for i in ids))
        result["arms"][arm] = item
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("measurements", type=Path)
    cli.add_argument("--export", type=Path)
    cli.add_argument("--directory", type=Path)
    args = cli.parse_args()
    if args.export:
        if not args.directory:
            cli.error("--export requires the original plan directory")
        run = export(args.export, args.directory)
        summary(run)
        with args.measurements.open("xb") as out:
            out.write(gzip.compress(json.dumps(run, separators=(",", ":")).encode(), mtime=0))
    print(json.dumps(summary(json.loads(gzip.decompress(args.measurements.read_bytes()))), indent=2))
