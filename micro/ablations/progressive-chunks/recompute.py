"""Recompute the large-reload chunk table from measurements.zip at P50, P95 and P99."""

import json
from math import ceil
from pathlib import Path
from statistics import median
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
SCENARIOS = ("large-only", "one-small", "small-burst")
ARMS = ("fixed-2", "fixed-8", "progressive")
DASH = "\u2014"


def nearest_rank(values, quantile):
    ordered = sorted(values)
    return ordered[ceil(quantile * len(ordered)) - 1]


def cell(value, fmt="{:.1f}"):
    return DASH.rjust(10) if value is None else fmt.format(value).rjust(10)


def main():
    with ZipFile(HERE / "measurements.zip") as archive:
        windows = [json.loads(line) for line in archive.read("windows.jsonl").splitlines()]
    saved = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))["summary"]
    mismatches = []
    header = ("scenario", "arm", "small P50", "small P95", "small P99",
              "large P50", "large P95", "large P99", "MiB/s", "reads")
    print(f"{header[0]:12s} {header[1]:12s} " + " ".join(h.rjust(10) for h in header[2:8])
          + f" {'MiB/s':>7s} {'reads':>6s}")
    for scenario in SCENARIOS:
        for arm in ARMS:
            rows = [w for w in windows if w["scenario"] == scenario and w["arm"] == arm]
            small = [s["ready_ms"] for w in rows for s in w["small"]]
            large = [w["large"]["ready_ms"] for w in rows]
            payload = sum(w["large"]["storage_bytes"] + sum(s["storage_bytes"] for s in w["small"])
                          for w in rows)
            mib = payload / (1 << 20) * 1000 / sum(w["window_ms"] for w in rows)
            calls = sum(w["large"]["read_calls"] for w in rows) / len(rows)
            got = {"small_ready_p50_ms": median(small) if small else None,
                   "small_ready_p95_ms": nearest_rank(small, 0.95) if small else None,
                   "large_ready_p50_ms": median(large),
                   "large_ready_p95_ms": nearest_rank(large, 0.95),
                   "mib_per_s": mib,
                   "mean_large_read_calls": calls}
            for key, value in got.items():
                want = saved[scenario][arm][key]
                if (want is None) != (value is None) or (
                        want is not None and abs(value - want) > 1e-6 * max(1.0, abs(want))):
                    mismatches.append(f"{scenario}/{arm} {key}: recomputed {value} vs summary.json {want}")
            print(f"{scenario:12s} {arm:12s} "
                  + cell(got["small_ready_p50_ms"]) + cell(got["small_ready_p95_ms"])
                  + cell(nearest_rank(small, 0.99) if small else None)
                  + cell(got["large_ready_p50_ms"]) + cell(got["large_ready_p95_ms"])
                  + cell(nearest_rank(large, 0.99))
                  + f" {mib:7.1f} {calls:6.2f}")
    for line in mismatches:
        print("MISMATCH", line)
    print(f"OK {len(SCENARIOS) * len(ARMS)} cells, {len(mismatches)} mismatches "
          f"(summary.json stores P50/P95; P99 is reported in README.md)")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
