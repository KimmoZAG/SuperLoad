"""Verify repeated Direct I/O, host-cache and completion-window trials."""
import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

from macro.qwen35_results import matches_for, p95, read, redact, require

MIB = 1 << 20
DIRECT = ("c4", "r4", "c8", "r8", "t1", "t2")
WARM = ("c4", "r4", "h4", "c8", "r8", "t1", "t2")
PASSES = {"base": DIRECT + ("s4", "s8", "st"), "io3": DIRECT,
          "hot": WARM, "gate": WARM, "audit": ("c8", "r8", "verify")}
SHAPES = {"4": [4]*7, "8": [4, 8, 8, 8], "t": [4, 24]}
BAILIAN = Path(__file__).parent / "results/deepseek-v2-lite+bailian-to-c"


def _bailian_plan():
    with ZipFile(BAILIAN / "measurements.zip") as z:
        return json.loads(z.read("public-serving-plan.json"))


def offsets():
    """First 24 planned arrivals only. Do not infer Bailian lengths or sharing."""
    plan = _bailian_plan()
    warmup = plan["trace_warmup_requests"]
    jobs = [j for session in plan["sessions"] for j in session["requests"]]
    first_arrival = next(j["arrival_ms"] for j in jobs if j["trace_ordinal"] == warmup)
    by_id = {j["id"]: j["arrival_ms"] for j in jobs}
    return [by_id[f"trace-{i}"] - first_arrival for i in range(129, 153)]


def coverage():
    """Upper bound with only warmup seeds, assuming a snapshot at every boundary."""
    plan = _bailian_plan()
    jobs = sorted((j for s in plan["sessions"] for j in s["requests"]), key=lambda j: j["trace_ordinal"])
    require([j["trace_ordinal"] for j in jobs] == list(range(672))
            and plan["block_size"] == 128 and plan["trace_warmup_requests"] == 129,
            "expected the published 128-token Bailian plan")
    timed = jobs[129:]
    # The archived planner hashes every cumulative prefix against the seed set.
    # A hybrid terminal state is usable only at a complete 2048-token boundary.
    require(all(0 <= j["blocks"]*128 < j["prompt_tokens"] for j in timed), "invalid seed overlap")
    counts = [j["blocks"] // 16 for j in timed]
    return dict(requests=len(timed), shared_128=sum(j["blocks"] > 0 for j in timed),
                shared_2048_upper_bound=sum(n > 0 for n in counts),
                max_shared_tokens=sum(counts)*2048,
                prompt_tokens=sum(j["prompt_tokens"] for j in timed),
                over_context=sum(j["prompt_tokens"] + j["output_tokens"] > 12288 for j in timed),
                by_blocks={str(n): counts.count(n) for n in sorted(set(counts))})


def export(root):
    data = {}
    for name, passes in PASSES.items():
        clients = {}
        for label in passes:
            rows = read(root / f"{name}-{label}.jsonl")
            for row in rows:
                for job in row["requests"]:
                    for item in (job.values() if label == "verify" else [job]):
                        redact(item)
            clients[label] = rows
        workers = [read(root / f"{name}.rank{r}.jsonl") for r in range(2)]
        data[name] = dict(clients=clients, workers=workers)
    return data


def index_workers(workers):
    require(len(workers) == 2, "expected two workers")
    indexed = []
    for rank, events in enumerate(workers):
        mapping = {}
        for event in events:
            # vLLM completions append the prompt index and an internal nonce.
            key, prompt, nonce = event["request_id"].rsplit("-", 2)
            require(prompt == "0" and nonce, "unexpected completion ID")
            require(event["rank"] == rank and key not in mapping, "wrong rank or duplicate event")
            mapping[key] = event
        indexed.append(mapping)
    return indexed


def audit_job(job, name, label, workers):
    pages = job["blocks"] * 20 + 31
    cached = name in ("hot", "gate", "audit") and label != PASSES[name][0]
    events = []
    for worker in workers:
        key = job["request_id"]
        require(key in worker, "missing reload")
        event = worker.pop(key)
        require(event["bytes"] == pages*MIB and event["payload_bytes"] == (pages-31)*MIB + 30*(MIB+24576)
                and 0 < event["ready_ms"] < math.inf, "wrong size or ready time")
        require(event["verified"] is (name == "audit"), "unexpected readback mode")
        if name != "base":
            require(event["storage_bytes"] == (0 if cached else pages*MIB)
                    and event["cached_pages"] == (pages if cached else 0), "unexpected cache accounting")
            require(1 <= event["release_group_size"] <= (8 if name in ("gate", "audit") else 1)
                    and event["ready_ms"] <= event["release_ms"] < math.inf, "invalid worker release")
        events.append(event)
    return events


def metrics(rows, workers, name, label, expected, arrivals):
    shape = "4" if label == "verify" else ("t" if "t" in label else label[-1])
    require([len(r["requests"]) for r in rows] == SHAPES[shape], "incomplete replay")
    require(all(r["round"] == i and r["warmup"] is (i == 0) and 0 < r["elapsed_s"] < math.inf
                for i, r in enumerate(rows)), "invalid warmup or timing")
    pairs = [item for row in rows for item in row["requests"]]
    jobs = [p["restored"] for p in pairs] if label == "verify" else pairs
    require([(j["record"], j["sha256"], j["blocks"]) for j in jobs] == expected, "different input plan")
    require(all(j["output_count"] == 16 and j["prompt_tokens"] == j["blocks"]*2048+64
                and 0 < j["ttft_ms"] <= j["latency_ms"] < math.inf for j in jobs), "bad response")
    if shape == "t":
        require([j["planned_ms"] for j in jobs[4:]] == arrivals and
                all(0 <= j["submitted_ms"] < rows[1]["elapsed_s"]*1000 for j in jobs[4:]),
                "wrong arrival plan")
    events = [] if label.startswith("s") else [audit_job(j, name, label, workers) for j in jobs]
    if label == "verify":
        refs = [p["reference"] for p in pairs]
        require(all(a["sha256"] == b["sha256"] and a["output_count"] == 16
                    for a, b in zip(refs, jobs)), "wrong serial reference")
        return dict(requests=len(jobs), **matches_for(refs, jobs)), jobs, []
    jobs, events = jobs[4:], events[4:]
    elapsed = sum(r["elapsed_s"] for r in rows[1:])
    result = dict(seconds=elapsed, output_tps=384/elapsed,
                  ttft_p95_ms=p95([j["ttft_ms"] for j in jobs]))
    if shape == "t":
        result["max_abs_drift_ms"] = max(abs(j["submitted_ms"] - j["planned_ms"]) for j in jobs)
    if events:
        if name != "base":
            result["storage_mib"] = sum(e["storage_bytes"] for pair in events for e in pair)/MIB
            result["cached_mib"] = sum(e["cached_pages"] for pair in events for e in pair)
            result["release_p95_ms"] = p95([max(e["release_ms"] for e in pair) for pair in events])
        result["ready_p95_ms"] = p95([max(e["ready_ms"] for e in pair) for pair in events])
    return result, jobs, events


def summarize(data):
    require(set(data) == set(PASSES), "missing service")
    expected = [(j["record"], j["sha256"], j["blocks"]) for row in data["base"]["clients"]["c4"]
                for j in row["requests"]]
    require([e[2] for e in expected] == [3, 3, 1, 1]*7 and len({e[1] for e in expected}) == 28,
            "expected 28 distinct windows")
    arrivals = offsets()
    isolated = [pair["reference"] for row in data["audit"]["clients"]["verify"][1:]
                for pair in row["requests"]]
    summary, references = {"bailian_static_seed_coverage": coverage()}, {}
    for name, passes in PASSES.items():
        run = data[name]
        require(set(run["clients"]) == set(passes), "missing or extra pass")
        workers = index_workers(run["workers"])
        stats, jobs, events = {}, {}, {}
        for label in passes:
            stats[label], jobs[label], events[label] = metrics(
                run["clients"][label], workers, name, label, expected, arrivals)
        require(not any(workers), "orphan worker event")
        summary[name] = dict(passes=stats)
        if name == "audit":
            summary[name]["verified_shards"] = sum(map(len, run["workers"]))
            continue
        if name == "base":
            references = {k: jobs["s"+k] for k in SHAPES}
            summary[name]["full_prefill_vs_serial"] = {
                k: matches_for(isolated, ref) for k, ref in references.items()}
        for shape, pair in (("4", ("r4", "h4") if passes == WARM else ("c4", "r4")),
                            ("8", ("c8", "r8")), ("t", ("t1", "t2"))):
            a, b = pair
            both = jobs[a] + jobs[b]
            ready = [max(e["ready_ms"] for e in ranks) for ranks in events[a] + events[b]]
            times = [stats[k]["seconds"] for k in pair]
            # Recompute quantiles from individual observations, never average two P95s.
            pooled = dict(labels=list(pair), requests=48, output_tps=768/sum(times),
                          repeat=matches_for(jobs[a], jobs[b]),
                          isolated_prefill=matches_for(isolated*2, both),
                          full_prefill=matches_for(references[shape]*2, both))
            pooled["first_mismatch_records"] = sorted({
                j["record"] for ref, j in zip(references[shape]*2, both, strict=True)
                if j["first_sha256"] != ref["first_sha256"]})
            for blocks, key in [(None, "all"), (1, "prefix_2048"), (3, "prefix_6144")]:
                group = [j for j in both if not blocks or j["blocks"] == blocks]
                pooled[key] = p95([j["ttft_ms"] for j in group])
                pooled["ready_"+key] = p95([t for j, t in zip(both, ready, strict=True)
                                            if not blocks or j["blocks"] == blocks])
            summary[name][shape] = pooled
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path, nargs="?")
    parser.add_argument("--export", type=Path, help="directory of private JSONL logs")
    args = parser.parse_args()
    if not args.measurements:
        print(json.dumps(offsets()))
    else:
        data = export(args.export) if args.export else json.loads(args.measurements.read_bytes())
        result = summarize(data)
        if args.export:
            with args.measurements.open("x", encoding="utf-8", newline="\n") as f:
                print(json.dumps(data, separators=(",", ":")), file=f)
        print(json.dumps(result, indent=2))
