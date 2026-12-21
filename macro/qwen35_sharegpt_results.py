"""Validate and summarize the two Qwen3.5 TP2 ShareGPT replays."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from macro.qwen35_results import p95, require


RESULTS = Path(__file__).with_name("results") / "qwen35-tp2+sharegpt"
SYSTEMS = {"SuperLoad": "superload.json", "LMCache": "lmcache.json"}
BLOCK_TOKENS = 2048
MIB = 1 << 20


def check_rounds(rows):
    require(len(rows) == 7, "expected one warmup and six timed rounds")
    plan = []
    for i, row in enumerate(rows):
        jobs = row["requests"]
        require(row["round"] == i and row["warmup"] == (i == 0)
                and 0 < row["elapsed_s"] < math.inf, "invalid round")
        require([job["blocks"] for job in jobs] == [3, 3, 1, 1], "unexpected batch")
        for job in jobs:
            require(job["prompt_tokens"] == job["blocks"] * BLOCK_TOKENS + 64
                    and job["output_count"] == 16
                    and 0 < job["ttft_ms"] <= job["latency_ms"] < math.inf, "invalid request")
            plan.append((job["record"], job["sha256"], job["blocks"], job["prompt_tokens"]))
    require(len({job[1] for job in plan}) == len(plan), "duplicate prompts")
    require(len({job["request_id"] for row in rows for job in row["requests"]}) == len(plan),
            "duplicate request IDs")
    return plan


def check_superload(run):
    jobs = [job for row in run["rounds"] for job in row["requests"]]
    require(len(run["workers"]) == 2, "expected two rank logs")
    for rank, events in enumerate(run["workers"]):
        require(len(events) == len(jobs), "incomplete rank log")
        for job in jobs:
            matches = [event for event in events if event["request_id"].startswith(job["request_id"] + "-")]
            require(len(matches) == 1, "missing or duplicate rank read")
            event = matches[0]
            blocks = job["blocks"]
            expected_bytes = (20 * blocks + 31) * MIB
            require(event["rank"] == rank and event["event"] == "read"
                    and event["tokens"] == blocks * BLOCK_TOKENS
                    and event["bytes"] == event["storage_bytes"] == expected_bytes
                    and event["payload_bytes"] == 20 * blocks * MIB + 30 * (MIB + 24576)
                    and event["cached_prefix_tokens"] == 0 and event["cached_pages"] == 0
                    and not event["verified"] and 0 < event["ready_ms"] < math.inf,
                    "unexpected SuperLoad transfer")


def summarize_rounds(rows):
    jobs = [job for row in rows[1:] for job in row["requests"]]
    seconds = sum(row["elapsed_s"] for row in rows[1:])
    output_tokens = sum(job["output_count"] for job in jobs)
    ttft = [job["ttft_ms"] for job in jobs]
    latency = [job["latency_ms"] for job in jobs]
    return {
        "requests": len(jobs),
        "output_tokens": output_tokens,
        "seconds": seconds,
        "output_tps": output_tokens / seconds,
        "ttft_p95_ms": p95(ttft),
        "latency_p95_ms": p95(latency),
        "ttft_mean_ms": mean(ttft),
        "latency_mean_ms": mean(latency),
        "prefix_2048_ttft_p95_ms": p95([job["ttft_ms"] for job in jobs if job["blocks"] == 1]),
        "prefix_6144_ttft_p95_ms": p95([job["ttft_ms"] for job in jobs if job["blocks"] == 3]),
    }


def summarize(directory):
    identity = json.loads((directory / "identity.json").read_bytes())
    with ZipFile(directory / "matched-replays.zip") as archive:
        runs = {name: json.loads(archive.read(member)) for name, member in SYSTEMS.items()}
    superload, lmcache = runs["SuperLoad"], runs["LMCache"]
    plan = check_rounds(superload["rounds"])
    require(plan == check_rounds(lmcache["rounds"]), "request plans differ")
    check_superload(superload)
    counts = identity["systems"]["LMCache"]["cache_counters"]
    require(counts["external_hit_tokens"] == sum(job[2] * BLOCK_TOKENS for job in plan)
            and counts["local_hit_tokens"] == counts["l1_hit_keys"] == 0
            and counts["l2_hit_keys"] > 0, "inconsistent LMCache hit counters")
    return {name: summarize_rounds(run["rounds"]) for name, run in runs.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=RESULTS)
    print(json.dumps(summarize(parser.parse_args().directory), indent=2))
