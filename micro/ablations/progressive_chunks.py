"""Measure fixed and arrival-driven large reload chunks on Ascend with Direct I/O."""

import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import permutations
import json
from math import ceil
import os
from pathlib import Path
from random import Random
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter_ns, sleep

from superload.dataset.geometry import Geometry
from superload.hardware.device import Ascend, stage_buffer
from superload.hardware.preflight import require_idle
from superload.runtime import ReloadScheduler


GEOMETRY = Geometry(layers=36, heads=2)
PAGE = GEOMETRY.page_bytes
MIB = 1 << 20
SEED = 20261207
LARGE_PAGES = 40
BUFFER_COUNT = 3
BUFFER_PAGES = 28
SHORT_PAGES = 6
ARMS = {
    "fixed-2": {"chunk_pages": 2},
    "fixed-8": {"chunk_pages": 8},
    "progressive": {"chunk_pages": 8, "min_chunk_pages": 2},
}
ARRIVALS = {
    "large-only": (),
    "one-small": ((25, 4),),
    "small-burst": ((8, 2), (18, 4), (40, 3), (65, 6), (90, 2)),
}
FILE_PAGES = LARGE_PAGES + sum(pages for _, pages in ARRIVALS["small-burst"])


class TracedScheduler(ReloadScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dispatches = []

    def _enqueue(self, stage, chunk, executor, action, *args):
        if stage == "read" and len(chunk.request.pages) > SHORT_PAGES:
            self.dispatches.append((perf_counter_ns(), chunk.end - chunk.begin))
        super()._enqueue(stage, chunk, executor, action, *args)


def measure(scheduler, base, arrivals):
    scheduler.dispatches.clear()
    start = perf_counter_ns()
    futures = [scheduler.submit(range(LARGE_PAGES), base)]
    begin = LARGE_PAGES
    for delay_ms, pages in arrivals:
        remaining = start + delay_ms * 1_000_000 - perf_counter_ns()
        if remaining > 0:
            sleep(remaining / 1_000_000_000)
        futures.append(scheduler.submit(range(begin, begin + pages), base + begin * PAGE))
        begin += pages
    results = [future.result(timeout=60) for future in futures]
    requests = []
    for result in results:
        if result.storage_bytes != result.pages * PAGE or result.bytes_copied != result.storage_bytes:
            raise RuntimeError("unexpected storage or HBM byte count")
        requests.append({
            "pages": result.pages,
            "submitted_ms": (result.submitted_ns - start) / 1e6,
            "ready_ms": result.ready_ms,
            "read_calls": result.read_calls,
            "disk_ms": result.disk_ns / 1e6,
            "storage_bytes": result.storage_bytes,
        })
    return {
        "large": requests[0],
        "small": requests[1:],
        "large_dispatches": [[(dispatched_ns - start) / 1e6, pages]
                             for dispatched_ns, pages in scheduler.dispatches],
        "window_ms": (max(result.ready_ns for result in results) - results[0].submitted_ns) / 1e6,
    }


def p95(values):
    return sorted(values)[ceil(len(values) * .95) - 1] if values else None


def summarize(rows):
    summary = {}
    for scenario in ARRIVALS:
        summary[scenario] = {}
        for arm in ARMS:
            selected = [row for row in rows if row["scenario"] == scenario and row["arm"] == arm]
            large = [row["large"] for row in selected]
            small = [request for row in selected for request in row["small"]]
            total = sum(request["storage_bytes"] for request in large + small)
            summary[scenario][arm] = {
                "windows": len(selected),
                "small_requests": len(small),
                "small_ready_p50_ms": median(r["ready_ms"] for r in small) if small else None,
                "small_ready_p95_ms": p95([r["ready_ms"] for r in small]),
                "large_ready_p50_ms": median(r["ready_ms"] for r in large),
                "large_ready_p95_ms": p95([r["ready_ms"] for r in large]),
                "mib_per_s": total / MIB / (sum(row["window_ms"] for row in selected) / 1000),
                "mean_large_read_calls": sum(r["read_calls"] for r in large) / len(large),
                "large_dispatch_pages": dict(sorted(Counter(
                    pages for row in selected for _, pages in row["large_dispatches"]
                ).items())),
            }
    return summary


def run(directory, rounds):
    directory.mkdir(parents=True, exist_ok=False)
    require_idle(directory)
    rng = Random(SEED)
    orders = list(permutations(ARMS))
    rows = []
    verified_pages = 0
    with NamedTemporaryFile(dir=directory, prefix=".kv-") as corpus, ExitStack() as stack:
        for _ in range(FILE_PAGES):
            corpus.write(rng.randbytes(PAGE))
        corpus.flush()
        os.fsync(corpus.fileno())
        device = stack.enter_context(Ascend(0))
        base = stack.enter_context(device.allocate(FILE_PAGES * PAGE))
        zero = stage_buffer(stack, device, PAGE)
        zero.view[:] = bytes(PAGE)
        schedulers = {
            arm: stack.enter_context(TracedScheduler(
                corpus.name, geometry=GEOMETRY, device=device, io="direct", policy="superload",
                buffer_count=BUFFER_COUNT, buffer_pages=BUFFER_PAGES,
                short_pages=SHORT_PAGES, short_chunk_pages=SHORT_PAGES, **options,
            )) for arm, options in ARMS.items()
        }
        for scenario, arrivals in ARRIVALS.items():
            page_count = LARGE_PAGES + sum(pages for _, pages in arrivals)
            for scheduler in schedulers.values():
                for page in range(page_count):
                    device.upload(base + page * PAGE, zero.address, PAGE)
                measure(scheduler, base, arrivals)
                for page in range(page_count):
                    expected = os.pread(corpus.fileno(), PAGE, page * PAGE)
                    if device.download(base + page * PAGE, PAGE) != expected:
                        raise RuntimeError(f"incorrect HBM bytes in {scenario}, page {page}")
                verified_pages += page_count
                measure(scheduler, base, arrivals)
        with (directory / "windows.jsonl").open("x", buffering=1) as log:
            scenarios = list(ARRIVALS)
            for repeat in range(rounds):
                if repeat % len(orders) == 0:
                    rng.shuffle(orders)
                rng.shuffle(scenarios)
                for scenario in scenarios:
                    for position, arm in enumerate(orders[repeat % len(orders)]):
                        row = measure(schedulers[arm], base, ARRIVALS[scenario])
                        row.update(scenario=scenario, arm=arm, repeat=repeat, position=position)
                        rows.append(row)
                        log.write(json.dumps(row, separators=(",", ":")) + "\n")
                if (repeat + 1) % len(orders) == 0:
                    print(f"Completed {repeat + 1}/{rounds} repetitions", flush=True)
    (directory / "summary.json").write_text(json.dumps({
        "page_bytes": PAGE, "large_pages": LARGE_PAGES, "short_pages": SHORT_PAGES,
        "short_chunk_pages": SHORT_PAGES, "buffer_count": BUFFER_COUNT, "buffer_pages": BUFFER_PAGES,
        "device": "Ascend:0", "io": "direct", "host_page_cache": False, "copy_priority": True,
        "arms": ARMS, "arrivals_ms_pages": ARRIVALS, "seed": SEED, "rounds": rounds,
        "verified_hbm_pages": verified_pages, "summary": summarize(rows),
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new output directory on the storage volume")
    parser.add_argument("--rounds", type=int, default=36)
    args = parser.parse_args()
    if args.rounds < 6 or args.rounds % 6:
        parser.error("--rounds must be a positive multiple of six")
    run(args.output, args.rounds)


if __name__ == "__main__":
    main()
