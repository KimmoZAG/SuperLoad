"""Rebuild two-rank service profiles using only the first two balanced passes."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from macro.qwen35_marginal_replay import schedule
from macro.qwen35_results import require, read
from superload.integrations.dynamic import payload_bytes
from superload.integrations.hybrid import PAGE, pages_for

PRIOR = Path(__file__).parent / "diagnostics/qwen35-pressure-20261222/measurements.json.gz"
PRIOR_SHA = "25553bfbb7b25888267ea4ea1fec7a855cdd95e1f1fe8e7f7c396bac409bb568"
MARGIN = 15


def prior():
    raw = PRIOR.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PRIOR_SHA, "wrong pressure archive")
    return json.loads(gzip.decompress(raw))


def export(root):
    cfg = json.loads((root / "fit.cfg").read_bytes())["kv_connector_extra_config"]
    require(not cfg["write_back"] and cfg["reload_policy"] == "always"
            and cfg["mode"] == "dynamic" and cfg["io"] == "direct", "expected sealed direct reads")
    entries = json.loads((root / "fit-index.json").read_bytes())["entries"]
    return dict(rows=read(root / "fit.jsonl"), entries=entries,
                ranks=[read(root / f"fit.rank{i}.jsonl") for i in range(2)])


def positive(n):
    return type(n) in (int, float) and math.isfinite(n) and n > 0


def paired(data, plan):
    entries = {e["key"]: e for e in data["entries"]}
    require(len(data["ranks"]) == 2 and len(entries) == len(plan) == len(data["entries"]),
            "wrong ranks or index")
    ranks = [iter(v) for v in data["ranks"]]
    seen = set()
    groups = {}
    for j, (rep, arm, k) in zip(data["rows"], schedule(), strict=True):
        ref = plan[str(k)]
        rid = j["request_id"]
        require((j["rep"], j["arm"], j["record"]) == (rep, arm, k), "wrong schedule")
        require(j["sha256"] == ref["sha256"] and j["prompt_tokens"] == ref["prompt_tokens"]
                and rid not in seen and j["output_count"] == 16, "invalid request")
        require(positive(j["ttft_ms"]) and j["ttft_ms"] <= j["latency_ms"]
                and positive(j["latency_ms"]), "bad timing")
        seen.add(rid)
        if arm in ("load", "prime"):
            entry = entries[ref["prefix"]]
            tokens = ref["tokens"]
            events = [next(iterator, None) for iterator in ranks]
            for rank, e in enumerate(events):
                require(e and e["request_id"].rsplit("-", 2)[0] == rid and e["rank"] == rank
                        and e["event"] == "read" and e["tokens"] == entry["tokens"] == tokens
                        and e["snapshot_page"] == entry["first_page"] and e["release_group_size"] == 1
                        and e["bytes"] == e["storage_bytes"] == pages_for(payload_bytes(tokens)) * PAGE
                        and e["payload_bytes"] == payload_bytes(tokens)
                        and e["cached_prefix_tokens"] == e["cached_pages"] == 0
                        and positive(e["ready_ms"]), "unmatched TP read")
            require(events[0]["request_id"] == events[1]["request_id"], "different TP ids")
            j = dict(j, service_ms=max(e["ready_ms"] for e in events))
        if rep >= 0:
            groups.setdefault((rep, k), {})[arm] = j
    require(all(next(iterator, None) is None for iterator in ranks), "extra TP activity")
    return [dict(rep=rep, record=k, tokens=plan[str(k)]["tokens"],
                 delta_ms=g["full"]["ttft_ms"] - g["load"]["ttft_ms"],
                 service_ms=g["load"]["service_ms"],
                 first=g["full"]["first_sha256"] == g["load"]["first_sha256"],
                 exact=g["full"]["output_sha256"] == g["load"]["output_sha256"])
            for (rep, k), g in groups.items()]


def fit(train, writes):
    require(train and all(r["rep"] in (0, 1) for r in train), "holdout leakage")
    service = median(r["service_ms"] for r in train)
    delta = median(r["delta_ms"] for r in train)
    return (dict(service_ms=service, saved_ms=max(0, service + delta)),
            dict(write_ms=median(writes), gain_ms=max(0, delta - MARGIN), max_hits=16))


def summary(data):
    pressure = prior()
    records = paired(data, pressure["plan"])
    profile, writes, stats = {}, {}, {}
    for length in (4096, 6144):
        key = str(length)
        block = [r for r in records if r["tokens"] == length]
        train = [r for r in block if r["rep"] < 2]
        test = [r for r in block if r["rep"] >= 2]
        costs = [max(a["write_ms"], b["write_ms"]) for a, b in zip(*pressure["pairs"]["ranks"], strict=True)
                 if a["event"] == "write" and a["tokens"] == length]
        profile[key], writes[key] = fit(train, costs)
        measured = profile[key]["service_ms"]
        predicted = profile[key]["saved_ms"] - measured
        original = 55 * length / 1000 - (20 + pages_for(payload_bytes(length)) * 1000 / 800)
        actual = [r["delta_ms"] for r in test]
        stats[key] = dict(train=len(train), test=len(test), write_samples=len(costs),
                          service_test_ms=median(r["service_ms"] for r in test),
                          predicted_ms=predicted, original_ms=original, median_test_ms=median(actual),
                          favorable=sum(d > MARGIN for d in actual),
                          old_absolute_error_ms=math.fsum(abs(original - d) for d in actual),
                          new_absolute_error_ms=math.fsum(abs(predicted - d) for d in actual))
    return dict(reload_profile=profile, write_profile=writes, margin_ms=MARGIN,
                validation=stats, pairs=records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("measurements", type=Path)
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()
    if args.export:
        payload = export(args.export)
        summary(payload)
        with args.measurements.open("xb") as out:
            out.write(gzip.compress(json.dumps(payload, separators=(",", ":")).encode(), mtime=0))
    print(json.dumps(summary(json.loads(gzip.decompress(args.measurements.read_bytes()))), indent=2))
