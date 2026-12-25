"""Recompute the 12-minute continuous holdout table from measurements.zip."""

import json
from math import ceil
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def nearest_rank(values, quantile):
    ordered = sorted(values)
    return ordered[ceil(quantile * len(ordered)) - 1]


def main():
    with ZipFile(HERE / "measurements.zip") as archive:
        plan = json.loads(archive.read("plan.json"))
        measured = [json.loads(line) for line in archive.read("windows.jsonl").splitlines()]
    saved = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    mismatches = []
    for window in measured:
        config = window["config"]
        requests = window["requests"]
        print(config)
        for group in ("low", "high"):
            times = sorted(row["ready_ms"] for row in requests if row["group"] == group)
            p99 = nearest_rank(times, 0.99)
            on_time = sum(t <= plan["deadlines_ms"][group] for t in times)
            attainment = on_time / len(times)
            print(f"  {group} n={len(times)} P99={p99:.2f} ms attainment={attainment:.2%}")
            reference = saved["validation"].get(config, {}).get(group, {})
            for key, value in (("ready_p99_ms", p99), ("attainment", attainment)):
                if key in reference and abs(reference[key] - value) > 1e-6 * max(1.0, abs(value)):
                    mismatches.append(f"{config}/{group} {key}: {value} vs {reference[key]}")
        payload = sum(row["pages"] for row in requests) * plan["page_bytes"]
        throughput = payload / (1 << 20) * 1e9 / window["elapsed_ns"]
        print(f"  throughput={throughput:.2f} MiB/s read_blocks={len(window['reads'])}")
    for line in mismatches:
        print("MISMATCH", line)
    print(f"OK {len(measured)} windows, {len(mismatches)} mismatches against summary.json")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
