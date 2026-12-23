"""Audit TP2 client rows against both workers and summarize nearest-rank tails."""

import argparse
import hashlib
import json
import math
import statistics
import struct
from pathlib import Path

ARMS = ("base", "warm", "fifo", "sl", "buffered", "verify", "sl2", "fifo2")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


def p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def redact(request):
    tokens = request.pop("tokens")
    request["output_count"] = len(tokens)
    request["output_sha256"] = hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()
    request["first_sha256"] = hashlib.sha256(struct.pack("<I", tokens[0])).hexdigest()


def export(root, names):
    result = {}
    for name in names:
        rows = read(root / f"{name}.jsonl")
        for row in rows:
            for job in row["requests"]:
                if name == "verify":
                    redact(job["reference"])
                    redact(job["restored"])
                else:
                    redact(job)
        result[name] = dict(rounds=rows)
        if name not in ("base", "warm"):
            result[name]["workers"] = [read(root / f"{name}.rank{r}.jsonl") for r in range(2)]
    return result


def summarize(data):
    require(set(data) == set(ARMS), "expected all controls, direct repeats and readback")
    result = {}
    expected = None
    measured = {}
    for name, run in data.items():
        rows = run["rounds"]
        require(len(rows) == 7 and all(row["round"] == i and row["warmup"] == (i == 0)
                and len(row["requests"]) == 4 and 0 < row["elapsed_s"] < math.inf
                for i, row in enumerate(rows)), "incomplete rounds")
        client = [item for row in rows for item in row["requests"]]
        jobs = [item["restored"] for item in client] if name == "verify" else client
        plan = [(j["record"], j["sha256"], j["blocks"], j["prompt_tokens"]) for j in jobs]
        if expected is None:
            expected = plan
        require(plan == expected and len({p[1] for p in plan}) == len(plan), "different plans")
        require(len({j["request_id"] for j in jobs}) == len(jobs), "duplicate client ID")
        require([p[2] for p in plan] == [3, 3, 1, 1] * 7, "wrong block distribution")
        require(all(j["output_count"] == 16 and j["prompt_tokens"] == j["blocks"]*2048 + 64
                    and 0 < j["ttft_ms"] <= j["latency_ms"] < math.inf for j in jobs), "bad client row")
        reload = name not in ("base", "warm")
        latency = {}
        if reload:
            require(len(run["workers"]) == 2, "missing TP rank")
            for rank, events in enumerate(run["workers"]):
                require(len(events) == len(jobs), "missing or extra worker event")
                for job in jobs:
                    key = job["request_id"]
                    matches = [e for e in events if e["request_id"].startswith(key + "-")]
                    require(len(matches) == 1, "missing or duplicate reload")
                    e = matches[0]
                    mib = 1 << 20
                    require(e["rank"] == rank and e["bytes"] == (20*job["blocks"] + 31)*mib
                            and e["payload_bytes"] == 20*job["blocks"]*mib + 30*(mib+24576)
                            and 0 < e["ready_ms"] < math.inf, "bad TP payload or timing")
                    if name == "verify":
                        require(e.get("verified") is True, "missing byte verification")
                    else:
                        require(not e.get("verified"), "timing includes verification")
                    latency[key] = max(latency.get(key, 0), e["ready_ms"])
        if name == "verify":
            for pair in client:
                a, b = pair["reference"], pair["restored"]
                require(a["sha256"] == b["sha256"] and a["output_count"] == 16, "invalid reference")
            result[name] = dict(requests=len(client), verified_shards=len(client)*2,
                                **matches_for([p["reference"] for p in client], jobs))
            continue
        measured[name] = jobs[4:]
        elapsed = [r["elapsed_s"] for r in rows[1:]]
        stats = dict(requests=24, seconds=sum(elapsed), median_round_s=statistics.median(elapsed),
                     output_tps=384 / sum(elapsed))
        for blocks, label in [(None, "all"), (1, "prefix_2048"), (3, "prefix_6144")]:
            items = [j for j in jobs[4:] if blocks is None or j["blocks"] == blocks]
            summary = dict(ttft_p95_ms=p95([j["ttft_ms"] for j in items]),
                           ttft_median_ms=statistics.median(j["ttft_ms"] for j in items))
            if reload:
                summary["max_rank_ready_p95_ms"] = p95([latency[j["request_id"]] for j in items])
            stats[label] = summary
        result[name] = stats
    for name, items in measured.items():
        result[name]["agreement"] = {other: matches_for(ref, items)
                                     for other, ref in measured.items() if other != name}
    for label in ("sl", "fifo"):
        pair = (label, label+"2")
        jobs = [j for arm in pair for j in measured[arm]]
        seconds = sum(result[arm]["seconds"] for arm in pair)
        result[label+"_pooled"] = dict(
            requests=len(jobs), output_tps=sum(j["output_count"] for j in jobs)/seconds,
            ttft_p95_ms=p95([j["ttft_ms"] for j in jobs]),
            prefix_2048_p95_ms=p95([j["ttft_ms"] for j in jobs if j["blocks"] == 1]),
            prefix_6144_p95_ms=p95([j["ttft_ms"] for j in jobs if j["blocks"] == 3]),
            agreement=matches_for(measured["base"]*2, jobs))
    return result


def matches_for(ref, jobs):
    return {field: sum(a[field] == b[field] for a, b in zip(ref, jobs, strict=True))
            for field in ("first_sha256", "output_sha256")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--export", type=Path, help="directory with raw client and worker JSONL files")
    args = parser.parse_args()
    if args.export:
        data = export(args.export, ARMS)
        summarize(data)
        with args.measurements.open("x", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
            file.write("\n")
    print(json.dumps(summarize(json.loads(args.measurements.read_bytes())), indent=2))
