"""Measure a single DRAM cache slot on the existing Tool & Agent contention cases."""

import argparse
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, sleep

from micro.workloads.comparison_data import p95
from superload import Ascend, CPU, ReloadScheduler
from superload.benchmark.prefix import CASES, CORPUS_SEED, STAGGER_MS
from superload.cli import positive, write_json
from superload.dataset.corpus import generate, page_bytes
from superload.dataset.prefix import GEOMETRY
from superload.hardware.preflight import require_idle


def measure_case(path, device, destination, pair, case, modes, *, io, buffer_pages):
    size = GEOMETRY.page_bytes
    with ReloadScheduler(path, geometry=GEOMETRY, device=device, io=io, chunk_pages=2,
                         buffer_pages=buffer_pages, **modes) as scheduler:
        base = perf_counter_ns()
        pending = {}
        for role in CASES[case]:
            offset = STAGGER_MS if (role == "small" and case == "large-first-25ms") else 0
            remaining = base + offset * 1_000_000 - perf_counter_ns()
            if remaining > 0:
                sleep(remaining / 1e9)
            target = destination + (0 if role == "small" else len(pair["small"]) * size)
            pending[role] = (target, scheduler.submit(pair[role], target))

        results = {}
        verified = 0
        for role, (target, future) in pending.items():
            result = future.result()
            if result.storage_bytes + (result.cached_pages + result.recovered_pages) * size != result.bytes_copied:
                raise RuntimeError("cache accounting does not match the uploaded bytes")
            # Check every recovery target and the first and last original pages outside the timed path.
            pages = pair[role]
            for position in {0, len(pages) - 1}:
                if device.download(target + position * size, size) != page_bytes(CORPUS_SEED, pages[position], size):
                    raise RuntimeError(f"wrong HBM bytes for {role} page {pages[position]}")
                verified += size
            results[role] = {**asdict(result), "ready_ms": result.ready_ms}
    return {"requests": results, "verified_hbm_bytes": verified,
            "elapsed_ns": max(row["ready_ns"] for row in results.values()) - base}


def summarize(rows):
    result = {}
    for method in sorted({row["method"] for row in rows}):
        result[method] = {}
        for case in CASES:
            runs = [row for row in rows if row["method"] == method and row["case"] == case]
            if not runs:
                continue
            entries = [record for run in runs for record in run["requests"].values()]
            result[method][case] = {
                "windows": len(runs),
                "hbm_ready_p95_ms": {role: p95([run["requests"][role]["ready_ms"] for run in runs])
                                     for role in CASES[case]},
                "hbm_gib_per_s": sum(row["bytes_copied"] for row in entries) / (1 << 30)
                / (sum(run["elapsed_ns"] for run in runs) / 1e9),
                **{key: sum(row[key] for row in entries) for key in
                   ("storage_bytes", "cached_pages", "recovered_pages", "host_cache_ns")},
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--io", choices=("direct", "buffered"), required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--pair-limit", type=positive)
    parser.add_argument("--pair-index", action="append", type=int)
    parser.add_argument("--repeat", type=positive, default=3)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--anchor-ttl-ms", type=float, default=50)
    parser.add_argument("--parity-xor", choices=("python", "numpy"), default="python")
    parser.add_argument("--buffer-pages", type=positive, default=2)
    parser.add_argument("--compare-staging-reuse", action="store_true")
    parser.add_argument("--compare-pending-leases", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    payload = args.plan.read_bytes()
    plan = json.loads(payload)
    if plan["page_bytes"] != GEOMETRY.page_bytes:
        raise ValueError("expected the official Tool & Agent page geometry")
    indices = args.pair_index if args.pair_index is not None else list(range(len(plan["pairs"])))
    indices = indices[:args.pair_limit]
    if len(indices) != len(set(indices)) or any(not 0 <= i < len(plan["pairs"]) for i in indices):
        raise ValueError("expected unique pair indices from the plan")
    pairs = [plan["pairs"][i] for i in indices]
    config = {"io": args.io, "device": args.device, "repeat": args.repeat, "seed": args.seed,
              "page_bytes": GEOMETRY.page_bytes, "anchor_ttl_ms": args.anchor_ttl_ms, "parity_xor": args.parity_xor,
              "plan_sha256": hashlib.sha256(payload).hexdigest(), "pair_indices": indices,
              "buffer_pages": args.buffer_pages, "compare_staging_reuse": args.compare_staging_reuse,
              "compare_pending_leases": args.compare_pending_leases}
    rows = []
    if args.output.exists():
        if not args.resume:
            raise FileExistsError(args.output)
        previous = json.loads(args.output.read_bytes())
        if any(previous.get(key, False) != value for key, value in config.items()):
            raise ValueError("checkpoint does not match the planned replay")
        rows = previous["rows"]
    completed = {row["pair"] for row in rows}
    capacity = max(sum(len(pair[role]) for role in ("small", "large")) for pair in pairs) * GEOMETRY.page_bytes
    args.corpus_root.mkdir(parents=True, exist_ok=True)
    if args.device != "cpu":
        preflight = args.output.parent / (args.output.stem + "-preflight")
        preflight.mkdir(parents=True, exist_ok=True)
        require_idle(preflight)
    rng = random.Random(args.seed)
    backend = CPU() if args.device == "cpu" else Ascend(int(args.device))
    with backend as device, device.allocate(capacity) as destination:
        for position, (number, pair) in enumerate(zip(indices, pairs)):
            a, e = pair["large"][0], pair["small"][0]
            controls = {"no-cache": {}, "cache-a": {"cached_pages": [a]}, "cache-e": {"cached_pages": [e]},
                        "parity": {"parity_pairs": [[a, e]], "anchor_ttl_ms": args.anchor_ttl_ms,
                                   "parity_xor": args.parity_xor}}
            if args.compare_staging_reuse:
                controls["parity-reuse"] = {**controls["parity"], "parity_reuse_staging": True}
            if args.compare_pending_leases:
                controls["parity-pending"] = {**controls["parity"], "parity_reuse_staging": True,
                                              "parity_keep_for_pending": True}
            order = [[(method, case) for method in controls for case in CASES] for _ in range(args.repeat)]
            for conditions in order:
                rng.shuffle(conditions)
            if number in completed:
                continue
            pages = set(pair["small"]) | set(pair["large"])
            with TemporaryDirectory(prefix="parity-", dir=args.corpus_root) as directory:
                root = Path(directory)
                generate(root, GEOMETRY, CORPUS_SEED, page_count=max(pages) + 1,
                         layouts=("page-first",), pages=pages)
                path = root / "page-first.bin"
                for trial, conditions in enumerate(order):
                    for method, case in conditions:
                        row = measure_case(path, device, destination, pair, case, controls[method], io=args.io,
                                           buffer_pages=args.buffer_pages)
                        rows.append({"pair": number, "trial": trial, "case": case, "method": method,
                                     "anchor": a, "peer": e, **row})
            write_json({**config, "summary": summarize(rows), "rows": rows}, args.output)
            print(f"{args.io} {position + 1}/{len(pairs)} pairs", flush=True)


if __name__ == "__main__":
    main()
