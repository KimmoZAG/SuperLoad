"""Rebuild the serial TP2 write-budget comparison from one reviewed plugin commit."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

PLUGIN = "da96f3bdb1b82da6e52fdc52cb0b71dd0618b447"
TRACE = "07cedc9ed8aff301994ac68ed4aede8123b7603673575eeba9dd677de663db17"
ROOT = Path(__file__).with_name("diagnostics") / "qwen35-capacity-20261222"
SCENARIOS = [(8192, cap, 400) for cap in (8192, 16384, 32768, 65536, 131072)] + [
    (2048, 65536, 400),
    (32768, 65536, 400),
    (8192, 65536, 300),
    (8192, 65536, 800),
]
ARMS = ["bypass"] + [
    f"{a}/{p}"
    for a in ("always", "second_touch", "adaptive")
    for p in ("append", "fifo", "lru", "lfu", "gdsf")
]


def rebuild(plugin, trace):
    # Launch in an isolated process. Both repositories provide a package named superload.
    with tempfile.TemporaryDirectory() as work:
        archive = Path(work) / "plugin.zip"
        subprocess.run(
            [
                "git",
                "-C",
                str(plugin),
                "archive",
                "--format=zip",
                "-o",
                str(archive.resolve()),
                PLUGIN,
                "superload",
            ],
            check=True,
        )
        result = subprocess.check_output(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                "import sys,runpy,json; m=runpy.run_path(sys.argv[1]); "
                "print(json.dumps(m['worker'](*sys.argv[2:])))",
                str(Path(__file__).resolve()),
                str(archive),
                str(trace.resolve()),
            ],
            cwd=work,
        )
    return json.loads(result)


def worker(archive, trace):
    sys.path.insert(0, archive)
    from superload.benchmark.eviction import prepare, replay, ReloadCosts

    data = Path(trace).read_bytes()
    if hashlib.sha256(data).hexdigest() != TRACE:
        raise ValueError("unexpected Bailian Trace A")
    plan = prepare([json.loads(row) for row in data.splitlines()], 128)
    results = []
    for capacity, budget, speed in SCENARIOS:
        opts = dict(
            capacity=capacity,
            budget=budget,
            costs=ReloadCosts(55, speed, 20, 15),
            fill=129,
            minimum=4096,
        )
        runs = {}
        for name in ARMS:
            admission, eviction = name.split("/") if name != "bypass" else ("bypass", "append")
            runs[name] = replay(plan, admission, eviction, **opts)
        results.append(
            dict(capacity_mib=capacity, write_budget_mib=budget, read_mib_s=speed, arms=runs)
        )
    return dict(plugin_commit=PLUGIN, trace_sha256=TRACE, projections=results)


def validate(data):
    if data["plugin_commit"] != PLUGIN or data["trace_sha256"] != TRACE:
        raise ValueError("input version mismatch")
    for case, schedule in zip(data["projections"], SCENARIOS, strict=True):
        capacity, budget, speed = schedule
        if (case["capacity_mib"], case["write_budget_mib"], case["read_mib_s"]) != schedule:
            raise ValueError("different schedule")
        if set(case["arms"]) != set(ARMS):
            raise ValueError("missing or unexpected arm")
        for name, result in case["arms"].items():
            fill, steady = result["fill"], result["steady"]
            if (fill["requests"], fill["skipped"], steady["requests"], steady["skipped"]) != (
                126,
                3,
                42114,
                815,
            ):
                raise ValueError("different request population")
            for phase in (fill, steady):
                if any(type(v) is not int or v < 0 for v in phase.values()):
                    raise ValueError("invalid counters")
                if not (
                    phase["reads"] <= phase["candidates"] <= phase["requests"]
                    and phase["writes"] + phase["reads"] <= phase["requests"]
                ):
                    raise ValueError("inconsistent request counters")
                if not 4096 * phase["reads"] <= phase["tokens"] <= 10240 * phase["reads"]:
                    raise ValueError("invalid matched lengths")
            written = fill["write_mib"] + steady["write_mib"]
            resident = written - fill["evicted_mib"] - steady["evicted_mib"]
            unused = written - fill["first_use_mib"] - steady["first_use_mib"]
            if (
                written > budget
                or not 0 <= resident <= capacity
                or not 0 <= unused <= written
                or (written, resident, unused)
                != (result["written_mib"], result["resident_mib"], result["unused_mib"])
            ):
                raise ValueError("unbalanced storage")
            if name == "bypass" and (written or fill["reads"] or steady["reads"]):
                raise ValueError("bypass must not transfer")
            if name.endswith("/append") and resident != written:
                raise ValueError("append evicted a snapshot")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--export", type=Path, help="new output file for a fresh projection")
    args = parser.parse_args()
    if bool(args.plugin) != bool(args.trace) or args.export and not args.plugin:
        parser.error("pass both --plugin and --trace for a new run")
    if args.plugin:
        fresh = rebuild(args.plugin, args.trace)
        validate(fresh)
        if args.export:
            with args.export.open("x", encoding="utf-8") as handle:
                json.dump(fresh, handle, separators=(",", ":"))
                handle.write("\n")
            return
    recorded = json.loads((ROOT / "projections.json").read_bytes())
    validate(recorded)
    if args.plugin and fresh != recorded:
        raise ValueError("replay differs from archived projections")
    for case in recorded["projections"]:
        print(case["capacity_mib"], case["write_budget_mib"], case["read_mib_s"])
        for name, run in case["arms"].items():
            print(name, run["steady"]["reads"], run["steady"]["tokens"], run["written_mib"])


if __name__ == "__main__":
    main()
