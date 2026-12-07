"""Compare whole-page reload with in-place repair of an idle KV block."""

import argparse
from contextlib import ExitStack
import ctypes
from dataclasses import dataclass
import json
from math import ceil
import os
from pathlib import Path
import random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from superload.dataset.corpus import Extent, read_spans
from superload.dataset.geometry import Geometry
from superload.hardware.device import Ascend, CPU, stage_buffer
from superload.hardware.preflight import require_idle


GEOMETRY = Geometry(layers=36, heads=2)
PLANES = GEOMETRY.layers * 2
STRIPE_TOKENS = 8
PLANE_STRIPE_BYTES = STRIPE_TOKENS * GEOMETRY.vector_bytes
STRIPE_BYTES = PLANES * PLANE_STRIPE_BYTES
STRIPES = GEOMETRY.tokens // STRIPE_TOKENS
BLOCKS = 2
ALL_TOKENS = (1 << GEOMETRY.tokens) - 1
CASES = {
    "prefix-1": ((0, 1),),
    "prefix-16": ((0, 16),),
    "prefix-32": ((0, 32),),
    "prefix-64": ((0, 64),),
    "disjoint-16": ((0, 8), (64, 72)),
    "full": ((0, GEOMETRY.tokens),),
}
MODES = {
    "page-full": ("page", False),
    "page-repair": ("page", True),
    "stripe-full": ("stripe", False),
    "stripe-repair": ("stripe", True),
}


@dataclass
class Residence:
    snapshot_page: int
    overwritten: int = 0
    tokens: int = GEOMETRY.tokens

    def note_write(self, first, end):
        if not 0 <= first < end <= self.tokens:
            raise ValueError("write falls outside the KV block")
        self.overwritten |= ((1 << (end - first)) - 1) << first

    def repair_mask(self, page, idle):
        return self.overwritten if idle and page == self.snapshot_page else (1 << self.tokens) - 1


@dataclass(frozen=True)
class Copy:
    source: int
    target: int
    size: int


def stripe_runs(mask):
    selected = [stripe for stripe in range(STRIPES)
                if (mask >> (stripe * STRIPE_TOKENS)) & ((1 << STRIPE_TOKENS) - 1)]
    runs = []
    for stripe in selected:
        if runs and runs[-1][1] == stripe:
            runs[-1] = (runs[-1][0], stripe + 1)
        else:
            runs.append((stripe, stripe + 1))
    return runs


def page_plan(page, block, mask):
    file_base = page * GEOMETRY.page_bytes
    copies = []
    reads = []
    staged = 0
    runs = stripe_runs(mask)
    full = runs == [(0, STRIPES)]
    for plane in range(PLANES):
        source = file_base + plane * GEOMETRY.plane_bytes
        target = (plane * BLOCKS + block) * GEOMETRY.plane_bytes
        for first, end in runs:
            offset = first * PLANE_STRIPE_BYTES
            length = (end - first) * PLANE_STRIPE_BYTES
            if not full:
                reads.append(Extent(source + offset, staged, length))
            copies.append(Copy(staged, target + offset, length))
            staged += length
    if full:
        reads = [Extent(file_base, 0, GEOMETRY.page_bytes)]
    return reads, copies, []


def stripe_plan(page, block, mask):
    file_base = page * GEOMETRY.page_bytes
    copies = []
    reads = []
    repack = []
    staged = 0
    runs = stripe_runs(mask)
    needs_repack = any(end - first > 1 for first, end in runs)
    for first, end in runs:
        count = end - first
        reads.append(Extent(file_base + first * STRIPE_BYTES, staged, count * STRIPE_BYTES))
        for plane in range(PLANES):
            target = (plane * BLOCKS + block) * GEOMETRY.plane_bytes + first * PLANE_STRIPE_BYTES
            packed_offset = staged + plane * count * PLANE_STRIPE_BYTES
            copies.append(Copy(packed_offset, target, count * PLANE_STRIPE_BYTES))
            if needs_repack:
                for stripe in range(count):
                    offset = staged + (stripe * PLANES + plane) * PLANE_STRIPE_BYTES
                    repack.append((offset, packed_offset + stripe * PLANE_STRIPE_BYTES))
        staged += count * STRIPE_BYTES
    return reads, copies, repack


def write_corpus(paths, payloads):
    with paths["page"].open("wb") as conventional, paths["stripe"].open("wb") as striped:
        for payload in payloads:
            conventional.write(payload)
            for stripe in range(STRIPES):
                for plane in range(PLANES):
                    offset = plane * GEOMETRY.plane_bytes + stripe * PLANE_STRIPE_BYTES
                    striped.write(payload[offset:offset + PLANE_STRIPE_BYTES])
        for file in (conventional, striped):
            file.flush()
            os.fsync(file.fileno())


def install_page(device, target, block, payload):
    source = ctypes.create_string_buffer(payload, len(payload))
    for plane in range(PLANES):
        size = GEOMETRY.plane_bytes
        device.upload(target + (plane * BLOCKS + block) * size, ctypes.addressof(source) + plane * size, size)


def overwrite(device, target, block, residue, intervals, replacement):
    for first, end in intervals:
        residue.note_write(first, end)
        for plane in range(PLANES):
            offset = (plane * BLOCKS + block) * GEOMETRY.plane_bytes + first * GEOMETRY.vector_bytes
            device.upload(target + offset, replacement, (end - first) * GEOMETRY.vector_bytes)


def verify(device, target, payloads):
    blob = device.download(target, BLOCKS * GEOMETRY.page_bytes)
    for block, payload in enumerate(payloads):
        expected = []
        for plane in range(PLANES):
            offset = (plane * BLOCKS + block) * GEOMETRY.plane_bytes
            expected.append(blob[offset:offset + GEOMETRY.plane_bytes])
        if b"".join(expected) != payload:
            raise RuntimeError(f"KV readback mismatch in block {block}")


def reload_page(device, target, stage, packed, file, layout, repair, page, block, residue):
    start = perf_counter_ns()
    mask = residue.repair_mask(page, idle=True) if repair else ALL_TOKENS
    planner = page_plan if layout == "page" else stripe_plan
    reads, copies, repack = planner(page, block, mask)
    planned = perf_counter_ns()
    read_calls, storage_bytes = read_spans(file, stage.view, reads)
    read_done = perf_counter_ns()
    upload_source = stage.address
    if repack:
        for source, dest in repack:
            packed.view[dest:dest + PLANE_STRIPE_BYTES] = stage.view[source:source + PLANE_STRIPE_BYTES]
        upload_source = packed.address
    packed_done = perf_counter_ns()
    for copy in copies:
        device.upload(target + copy.target, upload_source + copy.source, copy.size)
    completed = perf_counter_ns()
    h2d_bytes = sum(copy.size for copy in copies)
    expected = sum(end - first for first, end in stripe_runs(mask)) * STRIPE_BYTES
    if (storage_bytes, h2d_bytes) != (expected, expected):
        raise RuntimeError("transferred bytes disagree with the planned repair range")
    return {"ready_ns": completed - start, "plan_ns": planned - start, "read_ns": read_done - planned,
            "pack_ns": packed_done - read_done, "upload_ns": completed - packed_done,
            "read_calls": read_calls, "storage_bytes": storage_bytes,
            "h2d_calls": len(copies), "h2d_bytes": h2d_bytes}


def summarize(records):
    summary = {}
    for name in CASES:
        summary[name] = {}
        for mode in MODES:
            rows = [row for row in records if (row["case"], row["mode"]) == (name, mode)]
            ready = sorted(row["ready_ns"] for row in rows)
            summary[name][mode] = {
                "samples": len(rows), "p50_ms": median(ready) / 1e6,
                "p95_ms": ready[ceil(len(ready) * .95) - 1] / 1e6,
                **{key.replace("_ns", "_p50_ms"): median(row[key] for row in rows) / 1e6
                   for key in ("plan_ns", "read_ns", "pack_ns", "upload_ns")},
                **{key: median(row[key] for row in rows)
                   for key in ("read_calls", "storage_bytes", "h2d_calls", "h2d_bytes")},
            }
    return summary


def benchmark(paths, payloads, device, repeats, rng, io):
    records = []
    verified = 0
    replacement = ctypes.create_string_buffer(b"\xa5" * GEOMETRY.plane_bytes, GEOMETRY.plane_bytes)
    guard = rng.randbytes(GEOMETRY.page_bytes)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | (os.O_DIRECT if io == "direct" else 0)
    with ExitStack() as stack:
        files = {}
        for layout, path in paths.items():
            files[layout] = os.open(path, flags)
            stack.callback(os.close, files[layout])
        device = stack.enter_context(device)
        target = stack.enter_context(device.allocate(BLOCKS * GEOMETRY.page_bytes))
        stage = stage_buffer(stack, device, GEOMETRY.page_bytes)
        packed = stage_buffer(stack, device, GEOMETRY.page_bytes)
        install_page(device, target, 1, guard)
        for round_number in range(repeats + 2):
            order = list(CASES)
            rng.shuffle(order)
            for case in order:
                page = rng.randrange(len(payloads))
                install_page(device, target, 0, payloads[page])
                modes = list(MODES)
                rng.shuffle(modes)
                for mode in modes:
                    residue = Residence(page)
                    overwrite(device, target, 0, residue, CASES[case], ctypes.addressof(replacement))
                    layout, repair = MODES[mode]
                    row = reload_page(device, target, stage, packed, files[layout], layout, repair, page, 0, residue)
                    if round_number in (0, repeats + 1):
                        verify(device, target, (payloads[page], guard))
                        verified += BLOCKS * GEOMETRY.page_bytes
                    if round_number >= 2:
                        records.append({"round": round_number - 2, "case": case, "mode": mode, "page": page, **row})
            if round_number == 1 or round_number == repeats + 1 or (round_number - 1) % 10 == 0:
                print(f"Completed {max(0, round_number - 1)}/{repeats} timed rounds", flush=True)
    return records, verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--io", choices=("direct", "buffered"), default="direct")
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    payloads = [rng.randbytes(GEOMETRY.page_bytes) for _ in range(12)]
    device = CPU() if args.device == "cpu" else None
    with TemporaryDirectory(prefix="hbm-repair-", dir=args.data_dir) as temp:
        paths = {kind: Path(temp) / f"{kind}.bin" for kind in ("page", "stripe")}
        write_corpus(paths, payloads)
        if device is None:
            preflight = args.output.parent / f"{args.output.stem}-preflight"
            preflight.mkdir(exist_ok=True)
            require_idle(preflight)
            device = Ascend(int(args.device))
        records, verified = benchmark(paths, payloads, device, args.repeat, rng, args.io)
    result = {"device": args.device, "io": args.io, "seed": args.seed, "page_bytes": GEOMETRY.page_bytes,
              "planes": PLANES, "tokens_per_page": GEOMETRY.tokens, "stripe_tokens": STRIPE_TOKENS,
              "corpus_pages": len(payloads), "verified_target_bytes": verified, "cases": CASES,
              "summary": summarize(records), "records": records}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
