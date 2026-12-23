"""Audit scheduler decisions against both TP ranks and summarize a four-arm replay."""

import argparse
import gzip
import json
import math
from dataclasses import asdict
from pathlib import Path
from statistics import median

from macro.qwen35_cost_replay import ARMS, schedule
from macro.qwen35_dynamic_results import check_index, pairs
from macro.qwen35_results import matches_for, p95, read, require
from superload.integrations.hybrid import PAGE
from superload.integrations.prefix_store import prefix_key
from superload.integrations.reload_cost import ReloadCosts


def inputs(root, entries):
    """Derive exact longest matches from local tokens. Only digests leave the runner."""
    plans = json.loads((root / "dynamic-plan.json").read_bytes())[-32:]
    plans += json.loads((root / "hold4.json").read_bytes())
    lengths = sorted(set(entries.values()), reverse=True)
    result = []
    for item in plans:
        tokens = item["prompt"]
        require(item["sha256"] == prefix_key(tokens, len(tokens)), "wrong input")
        job = dict(record=item["record"], sha256=item["sha256"], prompt_tokens=len(tokens),
                   candidate_tokens=0, prefix_sha256=None)
        for length in lengths:
            if length < len(tokens):
                digest = prefix_key(tokens, length)
                if entries.get(digest) == length:
                    job.update(candidate_tokens=length, prefix_sha256=digest)
                    break
        result.append(job)
    return result


def client_id(event):
    return event["request_id"].rsplit("-", 2)[0]


def export(root):
    manifest = json.loads((root / "before.json").read_bytes())
    entries, _ = check_index(manifest, 128)
    plan = inputs(root, entries)
    data = dict(manifest=manifest, plan=plan)
    for name in ("trial", "confirm"):
        config = json.loads((root / f"{name}.cfg").read_bytes())
        extra = config["kv_connector_extra_config"]
        require(extra["write_back"] is False and extra["verify_load"] == (name == "confirm")
                and extra["mode"] == "dynamic" and extra["io"] == "direct"
                and extra["reload_policy"] == "cost", "wrong service")
        costs = extra["reload_costs"]
        require(data.setdefault("costs", costs) == costs, "calibration changed")
        rows = read(root / f"{name}.jsonl")
        by_id = {j["request_id"]: plan[j["record"]-129] for row in rows for j in row["requests"]}
        workers = [read(root / f"{name}.rank{rank}.jsonl") for rank in range(2)]
        for events in workers:
            for event in events:
                event["prefix_sha256"] = by_id[client_id(event)]["prefix_sha256"]
        data[name] = dict(rows=rows, workers=workers, decisions=read(root / f"{name}.decisions.jsonl"))
    return data


def decision_map(events, costs):
    pending = {}
    for event in events:
        key = client_id(event)
        require(key not in pending and type(event["pending_pages"]) is int
                and event["pending_pages"] >= 0, "duplicate or invalid decision")
        quote = costs.estimate(event["tokens"], event["pending_pages"])
        require(all(event[k] == v for k, v in asdict(quote).items()), "bad estimate")
        require(event["allocated_tokens"] == (quote.tokens if quote.reload else 0), "bad admission")
        pending[key] = event
    return pending


def audit(run, plan, costs, *, verify):
    decisions = decision_map(run["decisions"], costs)
    reads = pairs(run["workers"], verify)
    expected = [(0, wave, 0, "cost") for wave in range(4)] if verify else list(schedule())
    seen = set()
    for (epoch, wave, position, arm), row in zip(expected, run["rows"], strict=True):
        if verify:
            require(row["phase"] == "restart" and row["wave"] == wave, "bad verification order")
        else:
            require((row["epoch"], row["wave"], row["position"], row["phase"])
                    == (epoch, wave, position, arm), "bad trial order")
        require(0 < row["elapsed_s"] < math.inf and len(row["requests"]) == 8, "bad wave")
        for j, target in zip(row["requests"], plan[wave*8:wave*8+8], strict=True):
            rid = j["request_id"]
            require(rid not in seen and j["output_count"] == 16 and
                    0 < j["ttft_ms"] <= j["latency_ms"] <= row["elapsed_s"]*1000, "bad request")
            seen.add(rid)
            require(all(j[k] == target[k] for k in ("record", "sha256", "prompt_tokens")), "plan drift")
            n = target["candidate_tokens"]
            event = decisions.pop(rid, None)
            if n and arm in ("size", "cost"):
                require(event is not None and event["tokens"] == n, "missing estimate")
                if arm == "size":
                    require(event["pending_pages"] == 0, "queue in size-only arm")
                expected_tokens = event["allocated_tokens"]
            else:
                require(event is None, "unexpected estimate")
                expected_tokens = n if arm == "all" else 0
            pair = reads.pop((rid, "read"), None)
            require(bool(pair) == bool(expected_tokens), "unexpected or missing read")
            if pair:
                require(pair[0]["tokens"] == n and pair[0]["prefix_sha256"] == target["prefix_sha256"],
                        "wrong prefix")
                if event:
                    require(event["request_id"] == pair[0]["request_id"], "worker ID mismatch")
    require(not decisions and not reads, "orphan decision, write or read")


def summary(data):
    entries, pages = check_index(data["manifest"], 128)
    costs = ReloadCosts(**data["costs"])
    plan = data["plan"]
    require([j["record"] for j in plan] == list(range(129, 193)), "expected two 32-record windows")
    for j in plan:
        require(0 <= j["candidate_tokens"] < j["prompt_tokens"]
                and entries.get(j["prefix_sha256"], 0) == j["candidate_tokens"], "unknown prefix")
    for key in ("trial", "confirm"):
        audit(data[key], plan, costs, verify=key == "confirm")
    trial = data["trial"]
    rows = [r for r in trial["rows"] if r["epoch"]]
    jobs = {(r["epoch"], r["phase"], j["record"]): j for r in rows for j in r["requests"]}
    reads = pairs(trial["workers"], False)
    decisions = decision_map(trial["decisions"], costs)
    result = dict(snapshots=len(entries), mib_per_rank=pages, verified_reads=len(data["confirm"]["workers"][0]))
    for name, lo, hi in (("repeat", 129, 161), ("next", 161, 193), ("combined", 129, 193)):
        group = result[name] = {}
        for arm in ARMS:
            selected = [r for r in rows if r["phase"] == arm and lo <= r["requests"][0]["record"] < hi]
            observations = [j for r in selected for j in r["requests"]]
            ref = [jobs[r["epoch"], "native", j["record"]] for r in selected for j in r["requests"]]
            transfers = [reads[j["request_id"], "read"] for j in observations
                         if (j["request_id"], "read") in reads]
            quotes = [decisions[j["request_id"]] for j in observations if j["request_id"] in decisions]
            admitted = [(r, j) for r, j in zip(ref, observations, strict=True)
                        if (j["request_id"], "read") in reads]
            deltas = [v["ttft_ms"]-r["ttft_ms"] for v, r in zip(observations, ref, strict=True)]
            seconds = math.fsum(r["elapsed_s"] for r in selected)
            tps = [16*(hi-lo)/math.fsum(r["elapsed_s"] for r in selected if r["epoch"] == epoch)
                   for epoch in range(1, 5)]
            group[arm] = dict(
                requests=len(observations), reads=len(transfers),
                mib_per_rank=sum(a["bytes"] for a, b in transfers)//PAGE,
                matched_tokens=sum(a["tokens"] for a, b in transfers),
                hbm_p95_ms=p95([max(a["ready_ms"], b["ready_ms"]) for a, b in transfers]) if transfers else None,
                declines=sum(not e["reload"] for e in quotes),
                queue_declines=sum(not e["reload"] and costs.estimate(e["tokens"], 0).reload for e in quotes),
                elapsed_s=seconds, output_tps=16*len(observations)/seconds, round_tps=tps,
                ttft_p95_ms=p95([j["ttft_ms"] for j in observations]),
                ttft_median_delta_vs_native_ms=median(deltas),
                vs_native=matches_for(ref, observations),
                reads_vs_native=matches_for([r for r, _ in admitted], [j for _, j in admitted]),
                vs_first_native=matches_for([jobs[1, "native", j["record"]] for j in observations], observations))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export:
        records = export(args.export)
        summary(records)
        raw = json.dumps(records, separators=(",", ":")).encode()
        require(b'"prompt":' not in raw and b'"tokens":[' not in raw, "unexpected token array")
        args.archive.write_bytes(gzip.compress(raw, mtime=0))
    print(json.dumps(summary(json.loads(gzip.decompress(args.archive.read_bytes()))), indent=2))
