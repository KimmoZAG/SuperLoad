"""Measure resident H2D and the Longhorn host-staged reload path at queue depth one."""
import argparse
import json
import math
import mmap
import os
import random
import subprocess
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from superload.hardware.preflight import require_idle
from superload.dataset.corpus import Extent, read_spans
from superload.hardware.device import Ascend, stage_buffer


MIB = 1 << 20
GIB = 1 << 30
SIZES = (64 << 10, MIB, 9 * MIB, 18 * MIB, 36 * MIB, 128 * MIB, 180 * MIB)
MODES = ("pageable_h2d", "pinned_h2d", "longhorn_file_to_hbm")


def sample(device, dest, buffers, fd, mode, amount, offset, oracle):
    source = buffers[mode]
    start = perf_counter_ns()
    if mode == "longhorn_file_to_hbm":
        calls, count = read_spans(fd, source.view, (Extent(offset, 0, amount),))
        read_done = perf_counter_ns()
    else:
        calls, count = 0, amount
        read_done = start
        offset = 0
    device.upload(dest, source.address, amount)
    end = perf_counter_ns()

    if count != amount:
        raise ValueError("transfer returned the wrong byte count")
    width = 64
    for at in (0, amount - width):
        if device.download(dest + at, width) != oracle[offset + at:offset + at + width]:
            raise ValueError(f"{mode}: HBM bytes differ at file offset {offset + at}")
    return {"offset": offset, "elapsed_ns": end - start, "read_ns": read_done - start,
            "h2d_ns": end - read_done, "read_calls": calls}


def percentile(values, fraction):
    return sorted(values)[math.ceil(fraction * len(values)) - 1]


def summary(samples):
    elapsed = [row["elapsed_ns"] for row in samples]
    total_s = sum(elapsed) / 1e9
    size = samples[0]["bytes"]
    return {
        "samples": len(samples),
        "p50_ms": median(elapsed) / 1e6,
        "p95_ms": percentile(elapsed, .95) / 1e6,
        "amortized_gib_s": size * len(samples) / total_s / GIB,
        "operations_s": len(samples) / total_s,
        "file_read_p50_ms": median(row["read_ns"] for row in samples) / 1e6,
        "h2d_p50_ms": median(row["h2d_ns"] for row in samples) / 1e6,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=30)
    args = parser.parse_args()
    if args.rounds <= 0:
        raise ValueError("rounds must be positive")
    if any(size % mmap.PAGESIZE for size in SIZES):
        raise ValueError("transfer sizes must be aligned for Direct I/O")
    size_limit = max(SIZES)
    file = args.file.resolve(strict=True)
    oracle = file.read_bytes()
    if len(oracle) < size_limit:
        raise ValueError("input file is smaller than the largest transfer")
    mount = subprocess.check_output(["findmnt", "-n", "-T", str(file), "-o", "SOURCE,FSTYPE"], text=True).strip()
    result = {"device_index": args.device, "file": str(file), "mount": mount, "queue_depth": 1,
              "file_io": "O_DIRECT with ordinary aligned DRAM staging",
              "resident_h2d": "synchronous aclrtMemcpy, sources prefaulted and filled before timing",
              "seed": 1203, "samples": [], "summary": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(result["seed"])

    require_idle(args.output.parent)
    with ExitStack() as stack:
        device = stack.enter_context(Ascend(args.device))
        dest = stack.enter_context(device.allocate(size_limit))
        buffers = {mode: stage_buffer(stack, device, size_limit, pinned=(mode == "pinned_h2d"))
                   for mode in MODES}
        for mode in MODES[:2]:
            buffers[mode].view[:] = memoryview(oracle)[:size_limit]
        fd = os.open(file, os.O_RDONLY | os.O_DIRECT)
        stack.callback(os.close, fd)
        for amount in SIZES:
            for mode in MODES:
                for _ in range(3):
                    sample(device, dest, buffers, fd, mode, amount, 0, oracle)
            for trial in range(args.rounds):
                offset = rng.randrange((len(oracle) - amount) // mmap.PAGESIZE + 1) * mmap.PAGESIZE
                order = list(MODES)
                rng.shuffle(order)
                for mode in order:
                    row = sample(device, dest, buffers, fd, mode, amount, offset, oracle)
                    result["samples"].append(row | {"mode": mode, "bytes": amount, "round": trial})
            modes = {mode: summary([r for r in result["samples"] if r["mode"] == mode and r["bytes"] == amount])
                     for mode in MODES}
            result["summary"][amount] = modes
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(f"{amount / MIB:g} MiB", {m: round(row["amortized_gib_s"], 3)
                                           for m, row in modes.items()}, flush=True)


if __name__ == "__main__":
    main()
