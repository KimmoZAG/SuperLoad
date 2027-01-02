"""Compare the per-request latency structure of the four systems in one Bailian replay run.

Reads the raw result records of a completed job work directory (`superload.json`,
`bidaw.json`, `strata-io.json` and `lmcache/lmcache.json`) and prints prefix-reuse
cohort tables, tail composition, pairwise TTFT deltas against a base system, an
arrival-binned TTFT series, engine concurrency and decode pressure, and per-cohort
storage attribution. Standard library only; run from the repository root:

    python3 macro/bailian_latency_report.py <job>/work/formal
"""

import argparse
import json
from pathlib import Path

METHODS = ("superload", "bidaw", "strata-io", "lmcache")
COHORTS = {"b=0 (no reload)": lambda r: r["blocks"] == 0,
           "b=1-4 (small prefix)": lambda r: 1 <= r["blocks"] <= 4,
           "b=5-15 (mid prefix)": lambda r: 5 <= r["blocks"] <= 15,
           "b>=16 (large prefix)": lambda r: r["blocks"] >= 16}


def percentile(values, fraction):
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round(fraction * len(ordered))) - 1))
    return ordered[index]


def load_rows(work):
    data = {}
    for method in METHODS:
        path = work / ("lmcache/lmcache.json" if method == "lmcache" else f"{method}.json")
        record = json.loads(path.read_bytes())
        trials = record["trials"]
        rows = trials[0] if isinstance(trials[0], list) else trials
        data[method] = {row["case_id"]: row for row in rows}
    return data


def cohort_table(data):
    print("\n===== TTFT ms by prefix-reuse cohort =====")
    print(f"{'cohort':<22}" + "".join(f"{method:>26}" for method in METHODS))
    for label, predicate in COHORTS.items():
        line = f"{label:<22}"
        for method in METHODS:
            ttft = [r["ttft_ms"] for r in data[method].values() if predicate(r)]
            line += f"{f'n={len(ttft)} p50={percentile(ttft, .5):.0f} p99={percentile(ttft, .99):.0f}':>26}"
        print(line)


def tail_composition(data, tail_fraction=0.01):
    print("\n===== TTFT tail contributors: which cohort owns the worst slice =====")
    for method in METHODS:
        rows = sorted(data[method].values(), key=lambda r: -r["ttft_ms"])
        worst = rows[:max(1, int(round(len(rows) * tail_fraction)))]
        counts = {label: sum(1 for r in worst if predicate(r)) for label, predicate in COHORTS.items()}
        prompt = [r["prompt_tokens"] for r in worst]
        cached = [r.get("cached_tokens") or 0 for r in worst]
        uncached = [p - c for p, c in zip(prompt, cached)]
        print(f"{method}: worst-{tail_fraction:.0%} cohort mix {counts}; prompt p50={percentile(prompt, .5)}, "
              f"cached p50={percentile(cached, .5)}, uncached p50={percentile(uncached, .5)}")


def pairwise_deltas(data, base):
    print(f"\n===== pairwise TTFT delta vs {base} (ms, positive = other system slower) =====")
    reference = data[base]
    for method in METHODS:
        if method == base:
            continue
        deltas = [data[method][case]["ttft_ms"] - reference[case]["ttft_ms"] for case in reference]
        base_faster = sum(1 for d in deltas if d > 10)
        base_slower = sum(1 for d in deltas if d < -10)
        print(f"{method:>10}: p50={percentile(deltas, .5):+.1f} p95={percentile(deltas, .95):+.1f} "
              f"p99={percentile(deltas, .99):+.1f} max={max(deltas):+.0f} min={min(deltas):+.0f}; "
              f"{base} faster(>10ms) on {base_faster} requests, slower on {base_slower}")


def arrival_series(data, bins):
    print("\n===== time series: TTFT p99 per arrival bin =====")
    span = max(r["planned_arrival_ms"] for r in data[METHODS[0]].values())
    step = span / bins
    print(f"{'bin':<12}" + "".join(f"{i * span / bins / 1000:>8.0f}-{(i + 1) * span / bins / 1000:<5.0f}s"
                                   for i in range(bins)))
    for method in METHODS:
        series = []
        for index in range(bins):
            rows = [r for r in data[method].values()
                    if index * step <= r["planned_arrival_ms"] < (index + 1) * step]
            series.append(f"{percentile([r['ttft_ms'] for r in rows], .99) / 1000:.1f}s")
        print(f"{method:<12}" + "".join(f"{value:>13}" for value in series))


def engine_load(data):
    print("\n===== engine load: concurrency and decode pressure =====")
    for method in METHODS:
        rows = list(data[method].values())
        events = sorted([(r["arrival_ms"], 1) for r in rows] + [(r["finished_ms"], -1) for r in rows])
        live = peak = 0
        for _, delta in events:
            live += delta
            peak = max(peak, live)
        response = [r["finished_ms"] - r["arrival_ms"] for r in rows]
        per_token = [(r["token_ms"][-1] - r["token_ms"][0]) / (r["output_tokens"] - 1)
                     for r in rows if r["output_tokens"] > 8 and r.get("token_ms")]
        print(f"{method:>10}: peak_inflight={peak} resp p50={percentile(response, .5):.0f}ms "
              f"p99={percentile(response, .99):.0f}ms; per-token decode p50={percentile(per_token, .5):.1f}ms "
              f"p99={percentile(per_token, .99):.1f}ms")


def storage_by_cohort(data):
    print("\n===== storage bytes per cohort (mean MB) =====")
    for method in METHODS:
        parts = []
        for label, predicate in COHORTS.items():
            rows = [r for r in data[method].values() if predicate(r)]
            storage = [r.get("storage_bytes") or 0 for r in rows]
            parts.append(f"{label.split(' ')[0]}:{sum(storage) / len(rows) / 2**20:.2f}")
        print(f"{method:>10}: " + " ".join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="job work directory holding the four result records")
    parser.add_argument("--base", default="superload", choices=METHODS,
                        help="reference system for the pairwise delta table")
    parser.add_argument("--bins", type=int, default=6, help="arrival bins in the time series")
    args = parser.parse_args()
    data = load_rows(args.work)
    for method in METHODS:
        print(f"{method}: {len(data[method])} measured rows")
    cohort_table(data)
    tail_composition(data)
    pairwise_deltas(data, args.base)
    arrival_series(data, args.bins)
    engine_load(data)
    storage_by_cohort(data)


if __name__ == "__main__":
    main()
