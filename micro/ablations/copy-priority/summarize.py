"""Summarize paired effects for the fixed 16-pair Mooncake cohort, in ms."""
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def nearest(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1]


def values(row):
    chunks = row["chunks"]
    small, = [c for c in chunks if c["role"] == "small"]
    for c in chunks:
        assert c["read_submit_ns"] <= c["read_end_ns"] <= c["enqueue_ns"]
        assert c["enqueue_ns"] <= c["dispatch_ns"] <= c["copy_start_ns"] <= c["copy_end_ns"]
    raw = row["requests"]["small"]
    assert raw["pages"] == small["end"] and small["begin"] == 0
    assert abs(raw["ready_ms"] - (small["copy_end_ns"] - small["arrival_ns"]) / 1e6) < 1e-6
    assert all(r["storage_bytes"] == r["hbm_bytes"] == (8 << 20) * r["pages"]
               for r in row["requests"].values())
    choice = sum(c["queued_small"] > 0 and c["fifo_head"] == "large" for c in chunks)
    bypass = sum(c["role"] == "small" and c["fifo_head"] == "large" for c in chunks)
    # A larger chunk's active copy can occupy a copy resource after a small read finishes.
    overlap = any(c["role"] == "large" and c["copy_start_ns"] < small["read_end_ns"] < c["copy_end_ns"]
                  for c in chunks)
    return {
        "host_wait_ms": (small["copy_start_ns"] - small["read_end_ns"]) / 1e6,
        "queue_to_dispatch_ms": (small["dispatch_ns"] - small["enqueue_ns"]) / 1e6,
        "read_ready_ms": (small["read_end_ns"] - small["arrival_ns"]) / 1e6,
        "copy_service_ms": (small["copy_end_ns"] - small["copy_start_ns"]) / 1e6,
        "ready_ms": raw["ready_ms"], "ran_with_choice": int(bool(choice)),
        "bypassed": int(bool(bypass)), "ready_during_large_copy": int(overlap),
        "checked_pages": row["checked_pages"],
    }


def interval(samples):
    rng = random.Random(20261130)
    draws = [median(rng.choices(samples, k=len(samples))) for _ in range(10000)]
    return [nearest(draws, 0.025), nearest(draws, 0.975)]


def summarize(profile, rows, pair_writer):
    expected = {(r, p, a) for r in range(4) for p in range(16) for a in (False, True)}
    assert len(rows) == 128 and {(x["round"],x["pair"],x["copy_priority"]) for x in rows} == expected
    pairs = defaultdict(dict)
    observations = defaultdict(list)
    positions = Counter()
    for x in rows:
        arm, r, p = x["copy_priority"], x["round"], x["pair"]
        positions[p, arm, x["position"]] += 1
        v = values(x)
        pairs[p, r][arm] = v
        observations[arm].append(v)
    assert set(positions.values()) == {2} and len(positions) == 64
    stats = {}
    for key in ("host_wait_ms", "queue_to_dispatch_ms", "read_ready_ms", "copy_service_ms", "ready_ms"):
        stats[key] = {}
        for arm in (False, True):
            vals = [x[key] for x in observations[arm]]
            stats[key]["priority" if arm else "fifo"] = {"median": median(vals), "p95_pooled": nearest(vals, 0.95)}
        diffs = []
        for p in range(16):
            d = [pairs[p, r][False][key] - pairs[p, r][True][key] for r in range(4)]
            diffs.append(median(d))
            pair_writer.writerow([profile, p, key, *d, median(d)])
        stats[key]["paired_gain"] = {"median_across_pairs": median(diffs),
                                     "pair_bootstrap_95": interval(diffs),
                                     "pairs_positive": sum(d > 0 for d in diffs)}
    for arm in (False, True):
        stats["priority_counts" if arm else "fifo_counts"] = {
            k: sum(v[k] for v in observations[arm])
            for k in ("ran_with_choice", "bypassed", "ready_during_large_copy", "checked_pages")
        }
        stats["priority_counts" if arm else "fifo_counts"]["runs"] = len(observations[arm])
    return stats


def main():
    directory = Path(sys.argv[1])
    summary = {}
    with (directory / "paired-effects.csv").open("w", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(["profile", "pair", "metric", "round_1", "round_2", "round_3", "round_4", "pair_median"])
        metadata = json.loads((directory / "run.json").read_text())
        profiles = (("buffered",) if metadata["plan_sha256"].startswith("e503f0ae")
                    else ("direct", "buffered", "buffered-pinned"))
        for name in profiles:
            rows = [json.loads(line) for line in (directory / f"{name}.jsonl").read_text().splitlines()]
            summary[name] = summarize(name, rows, writer)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

if __name__ == "__main__":
    main()
