"""Verify every run, then summarize paired trials with the paper's round-level metrics."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import sys

import numpy as np


def quantile95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def change(before, after):
    return 100 * (after / before - 1)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_intervals(runs):
    """Resample complete request pairs, keeping both arms and all four rounds together."""
    n = len(runs) // 8
    pair_ids = np.random.default_rng(20261201).integers(n, size=(5000, n))
    rank = math.ceil(0.95 * n) - 1
    draws = {}
    for arm in ("rr", "size"):
        ordered = sorted((x for x in runs if x["arm"] == arm), key=lambda x: (x["round"], x["pair"]))
        stats = {}
        for role in ("small", "large"):
            durations = np.array([x["requests"][role]["ready_ms"] for x in ordered]).reshape(4, n)
            sampled = durations[:, pair_ids]
            stats[role] = np.median(np.partition(sampled, rank, axis=-1)[:, :, rank], axis=0)
        elapsed = np.array([x["elapsed_ms"] for x in ordered]).reshape(4, n)
        moved = np.array([sum(q["hbm_bytes"] for q in x["requests"].values()) for x in ordered],
                         dtype=np.int64).reshape(4, n)
        stats["throughput"] = np.median(moved[:, pair_ids].sum(axis=-1) / elapsed[:, pair_ids].sum(axis=-1), axis=0)
        draws[arm] = stats
    intervals = {}
    for k in ("small", "large", "throughput"):
        diff = change(draws["rr"][k], draws["size"][k]) * (-1 if k == "small" else 1)
        assert np.isfinite(diff).all()
        intervals[k + "_lo"], intervals[k + "_hi"] = np.percentile(diff, [2.5, 97.5])
    return intervals


def verify_dispatches(row, ref):
    history = row["read_dispatches"]
    ends = {"small": 0, "large": 0}
    eligible_large_choices = 0
    prev = None
    for role, begin, end, at, eligible in history:
        assert begin == ends[role] and end == min(begin + 2, len(ref[role]))
        ends[role] = end
        assert eligible in (1, 2)
        if eligible == 2:
            if row["arm"] == "size":
                assert role == "small"
            elif prev:
                assert role != prev
            else:
                assert role == ("small" if row["small_first"] else "large")
            eligible_large_choices += int(role == "large")
        prev = role
    for role in ends:
        v = row["requests"][role]
        assert ends[role] == v["pages"] == len(ref[role])
        assert v["hbm_bytes"] == v["storage_bytes"] == v["pages"] * (8 << 20)
    assert row["verified_pages"] == sum(min(2, len(ref[k])) for k in ends)
    assert abs(row["elapsed_ms"] - max(row["requests"]["large"]["ready_ms"],
                                      row["requests"]["small"]["ready_ms"] + row["gap"])) < 1e-5
    return eligible_large_choices


def metrics(rows):
    bytes_copied = sum(v["hbm_bytes"] for row in rows for v in row["requests"].values())
    return {"small_p95_ms": quantile95([r["requests"]["small"]["ready_ms"] for r in rows]),
            "large_p95_ms": quantile95([r["requests"]["large"]["ready_ms"] for r in rows]),
            "gib_s": (bytes_copied / 2**30) / (sum(r["elapsed_ms"] for r in rows) / 1000)}


def main():
    root = Path(sys.argv[1])
    raw = root / "measured"
    meta = json.loads((raw / "run.json").read_text())
    by_condition = defaultdict(list)
    matches = defaultdict(dict)
    rr_large = {}
    order_check = defaultdict(set)
    checked = 0
    for name in meta["plan_hashes"]:
        plan = json.loads((root / "plans" / (name + ".json")).read_text())
        n = len(plan["pairs"])
        for profile in ("buffered", "direct"):
            data = [json.loads(line) for line in (raw / f"{name}-{profile}.jsonl").read_text().splitlines()]
            expected = {(p, r, gap, arm) for p in range(n) for r in range(4)
                        for gap in (0, 25) for arm in ("rr", "size")}
            assert len(data) == len(expected)
            assert {(x["pair"], x["round"], x["gap"], x["arm"]) for x in data} == expected
            for x in data:
                pair, r, gap, arm = x["pair"], x["round"], x["gap"], x["arm"]
                assert x["cohort"] == name and x["profile"] == profile
                assert x["timestamp_ms"] == plan["pairs"][pair]["timestamp_ms"]
                extra = verify_dispatches(x, plan["pairs"][pair])
                key = (name, profile, gap)
                by_condition[key].append(x)
                matches[key + (pair, r)][arm] = x
                order_check[key + (pair, arm)].add((x["small_first"], x["position"]))
                if arm == "rr":
                    rr_large[key + (pair, r)] = extra
                checked += x["verified_pages"]
    assert all(len(choices) == 4 for choices in order_check.values())
    per_condition, per_round, per_match = [], [], []
    for key, runs in by_condition.items():
        name, profile, gap = key
        fields = {"cohort": name, "io": profile, "gap_ms": gap}
        arm_medians = {}
        round_metrics = {}
        for arm in ("rr", "size"):
            vals = [metrics([x for x in runs if x["round"] == r and x["arm"] == arm]) for r in range(4)]
            round_metrics[arm] = vals
            per_round.extend({**fields, "arm": arm, "round": r, **vals[r]} for r in range(4))
            arm_medians[arm] = {k: median(a[k] for a in vals) for k in vals[0]}
        rr, size = arm_medians["rr"], arm_medians["size"]
        pair_count = len({x["pair"] for x in runs})
        assert len(runs) == pair_count * 4 * 2
        record = {**fields, "pairs": pair_count}
        for metric in rr:
            record["rr_" + metric] = rr[metric]
            record["size_" + metric] = size[metric]
        record["smaller_p95_reduction_pct"] = -change(rr["small_p95_ms"], size["small_p95_ms"])
        record["larger_p95_change_pct"] = change(rr["large_p95_ms"], size["large_p95_ms"])
        record["throughput_change_pct"] = change(rr["gib_s"], size["gib_s"])
        record["rounds_smaller_p95_lower"] = sum(a["small_p95_ms"] > b["small_p95_ms"]
                                                for a, b in zip(round_metrics["rr"], round_metrics["size"]))
        record["rr_runs_with_contested_large_dispatch"] = sum(bool(rr_large[k]) for k in rr_large if k[:3] == key)
        record["rr_runs"] = len(runs) // 2
        record.update(paired_intervals(runs))
        per_condition.append(record)
    for key, m in matches.items():
        name, profile, gap, pair, r = key
        a, b = m["rr"], m["size"]
        def history(x):
            return [i[0] for i in x["read_dispatches"]]
        per_match.append({"cohort": name, "io": profile, "gap_ms": gap, "pair": pair, "round": r,
            "small_pages": a["requests"]["small"]["pages"], "rr_small_first_tie": a["small_first"],
            "rr_contested_large_dispatches": rr_large[key], "same_read_order": history(a) == history(b),
            "rr_large_finished_before_small_arrival": a["requests"]["large"]["ready_ms"] <= gap,
            "smaller_ready_gain_ms": a["requests"]["small"]["ready_ms"] - b["requests"]["small"]["ready_ms"],
            "rr_small_ms": a["requests"]["small"]["ready_ms"], "size_small_ms": b["requests"]["small"]["ready_ms"],
            "large_ready_gain_ms": a["requests"]["large"]["ready_ms"] - b["requests"]["large"]["ready_ms"]})
    write_csv(root / "conditions.csv", per_condition)
    write_csv(root / "rounds.csv", per_round)
    write_csv(root / "paired.csv", per_match)
    by_size = defaultdict(list)
    for x in per_match:
        k = (x["cohort"], x["io"], x["gap_ms"], math.ceil(x["small_pages"] / 2))
        by_size[k].append(x)
    mechanism = []
    for (name, io, gap, chunks), runs in by_size.items():
        pairs = sorted({x["pair"] for x in runs})
        gains = [median(x["smaller_ready_gain_ms"] for x in runs if x["pair"] == p) for p in pairs]
        mechanism.append({
            "cohort": name, "io": io, "gap_ms": gap, "small_chunks": chunks,
            "pairs": len(pairs), "matched_runs": len(runs),
            "rr_picked_large_with_both_eligible": sum(bool(x["rr_contested_large_dispatches"]) for x in runs),
            "same_complete_read_order": sum(x["same_read_order"] for x in runs),
            "median_paired_smaller_gain_ms": median(gains),
        })
    write_csv(root / "by-small-size.csv", mechanism)
    print(f"{len(matches)*2} complete runs, {checked} verified HBM endpoint pages, {len(per_condition)} conditions")


if __name__ == "__main__":
    main()
