"""Cross-check anonymized dynamic replay, TP2 worker events and both durable indices."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from macro.qwen35_results import matches_for, p95, read, require
from superload.integrations.dynamic import DynamicConfig, Entry, payload_bytes
from superload.integrations.hybrid import PAGE
from superload.integrations.prefix_store import prefix_key

ARMS = {"fine": 128, "coarse": 2048, "restart": 128, "paired": 128, "selective": 128}
PHASES = ("warm", "native1", "first", "repeat", "native2")
PAIRED = ("native0", "load0", "native1", "load1", "load2", "native2")
WARM = [i for i in range(129) if i not in (2, 32, 127)]
TIMED = list(range(129, 161))


def export(root, plan):
    inputs = {p["record"]: p["prompt"] for p in plan}
    result = {}
    for name in ARMS:
        rounds = read(root / f"{name}.jsonl")
        workers = [read(root / f"{name}.rank{rank}.jsonl") for rank in (0, 1)]
        index = "fine" if name in ("restart", "paired") else name
        manifest = json.loads((root / f"{index}-index.json").read_bytes())
        by_id = {}
        for row in rounds:
            for job in row["requests"]:
                tokens = inputs[job["record"]]
                require(len(tokens) == job["prompt_tokens"] and
                        prefix_key(tokens, len(tokens)) == job["sha256"], "plan mismatch")
                by_id[job["request_id"]] = tokens
        for events in workers:
            for event in events:
                tokens = by_id[event["request_id"].rsplit("-", 2)[0]]
                event["prefix_sha256"] = prefix_key(tokens, event["tokens"])
        result[name] = dict(rounds=rounds, workers=workers, manifest=manifest)
    return result


def pairs(workers, verify):
    require(len(workers) == 2, "expected two ranks")
    by_rank = []
    for rank, events in enumerate(workers):
        order = {}
        for event in events:
            kind = event["event"]
            key = (event["request_id"].rsplit("-", 2)[0], kind)
            length = event["tokens"]
            require(event["rank"] == rank and kind in ("read", "write") and key not in order,
                    "wrong rank, event or duplicate")
            require(event["payload_bytes"] == payload_bytes(length) and
                    event["bytes"] == Entry("", length, 0).blocks * PAGE, "invalid payload")
            if kind == "read":
                require(event["verified"] is verify and event["cached_pages"] == 0 and
                        event["storage_bytes"] == event["bytes"], "invalid readback or source")
            order[key] = event
        by_rank.append(order)
    a, b = by_rank
    require(a.keys() == b.keys(), "unpaired event")
    for key in a:
        require(all(a[key][field] == b[key][field] for field in
                    ("request_id", "prefix_sha256", "tokens", "bytes")), "rank mismatch")
        timing = "ready_ms" if key[1] == "read" else "write_ms"
        require(all(0 < events[key][timing] < math.inf for events in by_rank), "bad timing")
    return {k: (a[k], b[k]) for k in a}


def check_index(manifest, stride):
    header = manifest["header"]
    require(header["schema"] == 1 and header["capacity"] == 8192 and header["stride"] == stride,
            "invalid index header")
    entries = {}
    pages = 0
    for item in manifest["entries"]:
        entry = Entry(**item)
        require(entry.key not in entries and entry.first_page == pages and
                entry.tokens > 0 and DynamicConfig.boundary_for(entry.tokens, stride) == entry.tokens,
                "invalid index extent")
        entries[entry.key] = entry.tokens
        pages += entry.blocks
    require(pages <= header["capacity"], "over capacity")
    return entries, pages


def paired_deltas(by_phase, restored):
    """Compare two-pass mean TTFT within each input before stratifying by prefix."""
    groups = {}
    for a, b, c, d in zip(*(by_phase[k] for k in PAIRED[2:]), strict=True):
        require(len({j["record"] for j in (a, b, c, d)}) == 1, "unpaired record")
        length = restored.get(b["request_id"], 0)
        require(length == restored.get(c["request_id"], 0), "different sealed matches")
        group = "miss" if not length else "short" if length < 2048 else "whole_blocks"
        delta = (b["ttft_ms"] + c["ttft_ms"] - a["ttft_ms"] - d["ttft_ms"]) / 2
        groups.setdefault(group, []).append(delta)
    return {group: dict(records=len(values), faster=sum(v < 0 for v in values),
                        median_delta_ms=median(values)) for group, values in groups.items()}


def summarize(data):
    require(data.keys() == ARMS.keys(), "missing experiment")
    for name in ("restart", "paired"):
        if name in data:
            require(data["fine"]["manifest"] == data[name]["manifest"], "restart changed index")
    summary, plans, reference = {}, {}, {}
    for name, stride in ARMS.items():
        run = data[name]
        restart = name == "restart"
        sealed = restart or name == "paired"
        entries, pages = check_index(run["manifest"], stride)
        events = pairs(run["workers"], restart)
        restored = {rid: a["tokens"] for (rid, kind), (a, _) in events.items() if kind == "read"}
        phases = ("restart",) if restart else PAIRED if sealed else PHASES
        expected = [(phase, wave) for phase in phases for wave in range(16 if phase == "warm" else 4)]
        require([(r["phase"], r["wave"]) for r in run["rounds"]] == expected, "wrong phases")
        ids, writers, by_phase = set(), {}, {}
        stats = dict(snapshots=len(entries), mib_per_rank=pages)
        summary[name] = stats
        for phase in phases:
            waves = [r for r in run["rounds"] if r["phase"] == phase]
            jobs = [job for row in waves for job in row["requests"]]
            by_phase[phase] = jobs
            warm = phase == "warm"
            require([j["record"] for j in jobs] == (WARM if warm else TIMED), "wrong records")
            plan = [(j["record"], j["sha256"], j["prompt_tokens"]) for j in jobs]
            require(plan == plans.setdefault(warm, plan), "different inputs")
            reads, writes, ready, costs, hits, sources = [], [], [], [], [], {}
            elapsed = sum(row["elapsed_s"] for row in waves)
            for row in waves:
                require(0 < row["elapsed_s"] < math.inf and
                        len(row["requests"]) == (6 if warm and row["wave"] == 15 else 8), "bad wave")
                start = len(reads)
                for job in row["requests"]:
                    rid = job["request_id"]
                    require(rid not in ids and job["output_count"] == (1 if warm else 16)
                            and 0 < job["ttft_ms"] <= job["latency_ms"] <= row["elapsed_s"]*1000,
                            "bad client row")
                    ids.add(rid)
                    for kind in ("write", "read"):
                        if (rid, kind) not in events:
                            continue
                        a, b = events.pop((rid, kind))
                        n = a["tokens"]
                        digest = a["prefix_sha256"]
                        require(not phase.startswith("native") and entries.get(digest) == n,
                                "salted event or unknown extent")
                        if kind == "write":
                            require(not sealed and digest not in writers and n ==
                                    DynamicConfig.boundary_for(job["prompt_tokens"], stride), "bad write")
                            writers[digest] = phase
                            writes.append(a)
                            costs.append(max(a["write_ms"], b["write_ms"]))
                        else:
                            require(n < job["prompt_tokens"], "invalid restore length")
                            reads.append(a)
                            hits.append(job)
                            ready.append(max(a["ready_ms"], b["ready_ms"]))
                # Concurrent requests can finish in a different order from submission.
                for event in reads[start:]:
                    digest = event["prefix_sha256"]
                    require(sealed or digest in writers, "read before writer wave")
                    sources[digest] = "previous_service" if sealed else writers[digest]
            total = sum(j["prompt_tokens"] for j in jobs)
            matched = sum(e["tokens"] for e in reads)
            stats[phase] = dict(
                requests=len(jobs), prompt_tokens=total, reads=len(reads), matched_tokens=matched,
                reads_from={src: sum(sources[e["prefix_sha256"]] == src for e in reads)
                            for src in sorted(set(sources.values()))},
                writes=len(writes), written_mib_per_rank=sum(e["bytes"] for e in writes)//PAGE,
                read_mib_per_rank=sum(e["bytes"] for e in reads)//PAGE,
                ready_p95_ms=p95(ready) if reads else None, write_p95_ms=p95(costs) if writes else None,
                elapsed_s=elapsed, output_tps=sum(j["output_count"] for j in jobs)/elapsed,
                ttft_p95_ms=p95([j["ttft_ms"] for j in jobs]),
                waves_s=[row["elapsed_s"] for row in waves])
            if not warm and phase not in ("native0", "load0"):
                if phase == "native1":
                    reference[name] = jobs
                ref = reference["fine" if restart else name]
                by_record = {j["record"]: j for j in ref}
                stats[phase]["vs_native1"] = matches_for(ref, jobs)
                stats[phase]["hits_vs_native1"] = matches_for([by_record[j["record"]] for j in hits], hits)
                if phase == "repeat" and name == "fine":
                    reference["fine_repeat"] = jobs
                if restart:
                    stats[phase]["vs_repeat"] = matches_for(reference["fine_repeat"], jobs)
        require(not events and (sealed or entries.keys() == writers.keys()), "orphan events or entries")
        if name == "paired":
            stats["paired_deltas"] = paired_deltas(by_phase, restored)
            for arm in ("load", "native"):
                first, second = arm+"1", arm+"2"
                jobs = by_phase[first] + by_phase[second]
                stats[arm] = dict(
                    requests=len(jobs), reads=stats[first]["reads"] + stats[second]["reads"],
                    output_tps=sum(j["output_count"] for j in jobs) /
                    (stats[first]["elapsed_s"] + stats[second]["elapsed_s"]),
                    ttft_p95_ms=p95([j["ttft_ms"] for j in jobs]),
                    between_passes=matches_for(by_phase[first], by_phase[second]),
                    vs_native1=matches_for(by_phase["native1"] * 2, jobs))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if args.export:
        records = export(args.export, json.loads(args.plan.read_bytes()))
        summarize(records)
        args.measurements.write_text(json.dumps(records, separators=(",", ":"))+"\n", encoding="utf-8")
    print(json.dumps(summarize(json.loads(args.measurements.read_bytes())), indent=2))
