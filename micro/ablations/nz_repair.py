"""Replay public reload pairs with simulated overwrites of native NZ KV."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, replace
from itertools import chain
import json
import os
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns, sleep

from micro.ablations.hbm_repair import Residence
from micro.workloads.comparison_data import p95
from superload.benchmark.prefix import CORPUS_SEED, STAGGER_MS
from superload.dataset.corpus import page_bytes, write_at
from superload.dataset.prefix import GEOMETRY, SMALL_MAX
from superload.hardware.device import Ascend, CPU, stage_buffer
from superload.hardware.preflight import require_idle
from superload.runtime import ReloadScheduler


NZ_LANES = 16
STRIPE_TOKENS = 64
NZ_ROW_BYTES = NZ_LANES * GEOMETRY.dtype_bytes
CHANNEL_GROUPS = GEOMETRY.vector_bytes // NZ_ROW_BYTES
STRIPES = GEOMETRY.tokens // STRIPE_TOKENS
PLANES = GEOMETRY.layers * 2
PLANE_BYTES = GEOMETRY.plane_bytes
PAGE_BYTES = GEOMETRY.page_bytes
STRIPE_GEOMETRY = replace(GEOMETRY, tokens=STRIPE_TOKENS)
STRIPE_BYTES = STRIPE_GEOMETRY.page_bytes
GROUP_BYTES = GEOMETRY.tokens * NZ_ROW_BYTES
PART_BYTES = STRIPE_TOKENS * NZ_ROW_BYTES
MIB = 1 << 20
ARMS = ("native-full", "striped-full", "repair-by-logical-size", "repair-by-transfer-size")
HYBRID = "hybrid-repair"
NATIVE_FILE_ARMS = ("native-full", HYBRID)
ARRIVALS = (0, STAGGER_MS)


@dataclass(frozen=True)
class TargetPool:
    base: int
    capacity: int

    def plane(self, slot, plane):
        return self.base + (plane * self.capacity + slot) * PLANE_BYTES

    def spans(self, slot, stripe):
        if stripe is None:
            return tuple((self.plane(slot, plane), PLANE_BYTES) for plane in range(PLANES))
        return tuple((self.plane(slot, plane) + group * GROUP_BYTES + stripe * PART_BYTES, PART_BYTES)
                     for plane in range(PLANES) for group in range(CHANNEL_GROUPS))

    def regions(self, slots):
        width = len(slots) * PLANE_BYTES
        return tuple((start, start + width) for start in (self.plane(slots.start, p) for p in range(PLANES)))


@dataclass(frozen=True)
class NZTargets:
    pool: TargetPool
    units: tuple

    def __getitem__(self, positions):
        return tuple(self.pool.spans(slot, stripe) if plane is None else
                     ((self.pool.plane(slot, plane), PLANE_BYTES),)
                     for slot, stripe, plane in self.units[positions])


@dataclass(frozen=True)
class Transfer:
    file_units: tuple
    targets: NZTargets
    reserved: tuple
    priority_units: int
    expected_bytes: int

    def submit(self, scheduler):
        return scheduler._submit(self.file_units, self.targets, self.reserved, perf_counter_ns(),
                                 priority_pages=self.priority_units)


def native_units(locations):
    return (max(locations.values()) + 1) * STRIPES


def make_transfer(arm, pool, pages, slots, residues, locations):
    file_units = []
    targets = []
    sidecar = native_units(locations) if arm == HYBRID else 0
    for page, slot in zip(pages, slots, strict=True):
        if arm == "native-full":
            file_units.append(locations[page])
            targets.append((slot, None, None))
            continue
        resident = residues.get(slot)
        if resident is None or arm == "striped-full":
            mask = (1 << GEOMETRY.tokens) - 1
        else:
            mask = resident.repair_mask(page, idle=True)
        if arm == HYBRID:
            if 0 < mask < (1 << STRIPE_TOKENS):
                file_units.append(sidecar + locations[page])
                targets.append((slot, 0, None))
            else:
                # Each transfer unit is one native K/V plane in this geometry.
                base = locations[page] * STRIPES
                file_units.extend(range(base, base + STRIPES))
                targets.extend((slot, None, plane) for plane in range(PLANES))
            continue
        for stripe in range(STRIPES):
            if (mask >> (stripe * STRIPE_TOKENS)) & ((1 << STRIPE_TOKENS) - 1):
                file_units.append(locations[page] * STRIPES + stripe)
                targets.append((slot, stripe, None))
    if not file_units:
        raise ValueError("public replay requires a nonempty repair or full reload")
    unit_bytes = PAGE_BYTES if arm == "native-full" else STRIPE_BYTES
    priority = len(pages) * STRIPES if arm in ("repair-by-logical-size", HYBRID) else len(file_units)
    return Transfer(tuple(file_units), NZTargets(pool, tuple(targets)), pool.regions(slots), priority,
                    len(file_units) * unit_bytes)


def file_locations(pages, compact):
    if not compact:
        return {page: page for page in pages}
    locations = {}
    previous, position = None, -1
    for page in sorted(pages):
        position += 1 if previous is None or page == previous + 1 else 2
        locations[page] = position
        previous = page
    return locations


def corpus_bytes_per_page(arms):
    striped = PAGE_BYTES if any(arm not in NATIVE_FILE_ARMS for arm in arms) else 0
    sidecar = STRIPE_BYTES if HYBRID in arms else 0
    return PAGE_BYTES + striped + sidecar


def make_corpus(root, locations, arms=ARMS):
    native_path, stripe_path = (root / f"{name}.bin" for name in ("native", "stripe"))
    size = (max(locations.values()) + 1) * PAGE_BYTES
    has_sidecar = HYBRID in arms
    if has_sidecar and (STRIPES != PLANES or STRIPE_BYTES != PLANE_BYTES):
        raise ValueError("hybrid replay needs one transfer unit per native K/V plane")
    with ExitStack() as stack:
        native = stack.enter_context(native_path.open("xb"))
        striped = None
        if any(arm not in NATIVE_FILE_ARMS for arm in arms):
            striped = stack.enter_context(stripe_path.open("xb"))
            striped.truncate(size)
        sidecar_size = (max(locations.values()) + 1) * STRIPE_BYTES if has_sidecar else 0
        padded_sidecar = ((sidecar_size + PAGE_BYTES - 1) // PAGE_BYTES) * PAGE_BYTES
        native.truncate(size + padded_sidecar)
        for page, slot in sorted(locations.items()):
            data = page_bytes(CORPUS_SEED, page, PAGE_BYTES)
            base = slot * PAGE_BYTES
            write_at(native.fileno(), data, base)
            source = memoryview(data)
            stripes = STRIPES if striped is not None else int(has_sidecar)
            for stripe in range(stripes):
                offset = stripe * PART_BYTES
                block = b"".join(source[group + offset:group + offset + PART_BYTES]
                                 for group in range(0, PAGE_BYTES, GROUP_BYTES))
                if striped is not None:
                    write_at(striped.fileno(), block, base + stripe * STRIPE_BYTES)
                if has_sidecar and stripe == 0:
                    write_at(native.fileno(), block, size + slot * STRIPE_BYTES)
        for file in (native,) if striped is None else (native, striped):
            os.fsync(file.fileno())
    return native_path, stripe_path if striped is not None else None


def mark_overwrites(pair, slots, coverage):
    residues = {}
    for role in (("small",) if coverage == "small" else ("small", "large")):
        for page, slot in zip(pair[role], slots[role], strict=True):
            entry = Residence(page, tokens=GEOMETRY.tokens)
            entry.note_write(0, STRIPE_TOKENS)
            residues[slot] = entry
    return residues


def overwrite(device, pool, residues, pattern):
    for slot in residues:
        for address, size in pool.spans(slot, 0):
            device.upload(address, pattern, size)


def verify(pair, slots, device, pool):
    count = 0
    for role, window in slots.items():
        indices = range(len(window)) if role == "small" else sorted({0, len(window) - 1})
        for position in indices:
            slot = window[position]
            actual = b"".join(device.download(address, size) for address, size in pool.spans(slot, None))
            if actual != page_bytes(CORPUS_SEED, pair[role][position], PAGE_BYTES):
                raise RuntimeError(f"wrong NZ bytes in {role} block {slot}")
            count += 1
    return count


def replay(scheduler, transfers, roles, gap):
    start = perf_counter_ns()
    futures = {}
    for pos, role in enumerate(roles):
        remaining = start + pos * gap * 1_000_000 - perf_counter_ns()
        if remaining > 0:
            sleep(remaining / 1e9)
        futures[role] = transfers[role].submit(scheduler)
    rows = {}
    for role, future in futures.items():
        result = future.result(timeout=180)
        expected = transfers[role].expected_bytes
        if (result.storage_bytes, result.bytes_copied) != (expected, expected):
            raise RuntimeError(f"incorrect byte accounting for {role}")
        rows[role] = {"ready_ms": result.ready_ms, "arrival_ms": (result.submitted_ns - start) / 1e6,
                      "finished_ms": (result.ready_ns - start) / 1e6, "units": result.pages,
                      "priority_units": transfers[role].priority_units,
                      "bytes": result.storage_bytes, "read_calls": result.read_calls,
                      "read_ms": result.disk_ns / 1e6, "upload_ms": result.upload_ns / 1e6}
    return rows


def scheduler_for(device, corpus, stripe, args):
    units = STRIPES if stripe else 1
    return ReloadScheduler(corpus, geometry=STRIPE_GEOMETRY if stripe else GEOMETRY,
                           device=device, io=args.io, chunk_pages=8 * units, min_chunk_pages=2 * units,
                           short_pages=SMALL_MAX * units, short_chunk_pages=SMALL_MAX * units,
                           buffer_count=3, device_scatter_library=args.scatter_library,
                           device_scatter_pages=STRIPES if stripe else 1)


def measure(name, pairs, log, args, rng, pair_offset):
    pages = set(chain.from_iterable(pair[role] for pair in pairs for role in ("small", "large")))
    locations = file_locations(pages, compact=args.device == "cpu")
    capacity = max(sum(len(pair[role]) for role in ("small", "large")) for pair in pairs)
    verified = 0
    records = []
    with TemporaryDirectory(prefix=f"{name}-", dir=args.data_dir) as directory, ExitStack() as stack:
        native, striped = make_corpus(Path(directory), locations, args.arm)
        if args.device != "cpu":
            preflight = args.output / f"{name}-{pair_offset}-preflight"
            preflight.mkdir()
            require_idle(preflight)
        device = stack.enter_context(CPU() if args.device == "cpu" else Ascend(int(args.device)))
        pool = TargetPool(stack.enter_context(device.allocate(capacity * PAGE_BYTES)), capacity)
        pattern = stage_buffer(stack, device, PART_BYTES)
        pattern.view[:] = b"\xa5" * PART_BYTES
        native_scheduler = stack.enter_context(scheduler_for(device, native, False, args))
        schedulers = {"native-full": native_scheduler}
        if striped is not None:
            stripe_scheduler = stack.enter_context(scheduler_for(device, striped, True, args))
            schedulers.update((arm, stripe_scheduler) for arm in args.arm if arm not in NATIVE_FILE_ARMS)
        if HYBRID in args.arm:
            schedulers[HYBRID] = stack.enter_context(scheduler_for(device, native, True, args))
        for pair_index, pair in enumerate(pairs):
            small_pages = len(pair["small"])
            slots = {"small": range(small_pages), "large": range(small_pages, small_pages + len(pair["large"]))}
            residues = mark_overwrites(pair, slots, args.coverage)
            plans = {arm: {role: make_transfer(arm, pool, pair[role], slots[role], residues, locations) for role in slots}
                     for arm in schedulers}
            # Install the original native bytes before the synthetic block owner writes them.
            replay(native_scheduler, plans["native-full"], ("small", "large"), 0)
            for repetition in range(args.rounds):
                for gap in ARRIVALS:
                    roles = ("large", "small")
                    if gap == 0 and (pair_offset + pair_index + repetition) % 2:
                        roles = roles[::-1]
                    order = list(args.arm)
                    rng.shuffle(order)
                    for arm in order:
                        overwrite(device, pool, residues, pattern.address)
                        requests = replay(schedulers[arm], plans[arm], roles, gap)
                        if repetition == 0 and gap == 0:
                            verified += verify(pair, slots, device, pool)
                        row = {"workload": name, "pair": pair_offset + pair_index, "timestamp_ms": pair["timestamp_ms"],
                               "round": repetition, "gap_ms": gap, "arm": arm, "requests": requests,
                               "logical_bytes": (small_pages + len(pair["large"])) * PAGE_BYTES}
                        records.append(row)
                        log.write(json.dumps(row, separators=(",", ":")) + "\n")
            print(f"{name}: completed pair {pair_offset + pair_index + 1}", flush=True)
    return records, verified


def summarize(records, arms):
    results = {}
    for name in sorted({row["workload"] for row in records}):
        results[name] = {}
        for gap in ARRIVALS:
            methods = results[name][gap] = {}
            for arm in arms:
                rows = [row for row in records if (row["workload"], row["gap_ms"], row["arm"]) == (name, gap, arm)]
                rounds = sorted({row["round"] for row in rows})
                time_s = sum(max(req["finished_ms"] for req in row["requests"].values()) for row in rows) / 1000
                methods[arm] = {
                    "windows": len(rows), "logical_mib_per_s": sum(row["logical_bytes"] for row in rows) / MIB / time_s,
                    **{role: {"ready_p95_ms": median(p95([row["requests"][role]["ready_ms"] for row in rows
                                                         if row["round"] == run]) for run in rounds),
                              "read_mib": sum(row["requests"][role]["bytes"] for row in rows) / MIB,
                              "read_calls": sum(row["requests"][role]["read_calls"] for row in rows)}
                       for role in ("small", "large")},
                }
    return results


def corpus_batches(pairs, max_mib, arms=ARMS):
    if max_mib is None:
        yield pairs
        return
    per_page = corpus_bytes_per_page(arms)
    max_pages = max_mib * MIB // per_page
    batch = []
    materialized = set()
    for pair in pairs:
        pages = set(pair["small"]) | set(pair["large"])
        if len(pages) > max_pages:
            raise ValueError(f"one request pair needs {len(pages) * per_page // MIB} MiB of corpus space")
        if batch and len(materialized | pages) > max_pages:
            yield batch
            batch, materialized = [], set()
        batch.append(pair)
        materialized.update(pages)
    if batch:
        yield batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, help="scratch volume for generated KV files")
    parser.add_argument("--max-corpus-mib", type=int, help="batch the replay to bound the two corpora's data size")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--arm", action="append", choices=(*ARMS, HYBRID))
    parser.add_argument("--pair-limit", type=int)
    parser.add_argument("--coverage", choices=("small", "both"), default="small")
    parser.add_argument("--device", default="0")
    parser.add_argument("--io", choices=("direct", "buffered"), default="direct")
    parser.add_argument("--scatter-library", type=Path)
    args = parser.parse_args()
    args.arm = tuple(args.arm) if args.arm else ARMS
    if len(set(args.arm)) != len(args.arm):
        parser.error("each arm may be selected once")
    if args.rounds < 1 or (args.pair_limit is not None and args.pair_limit < 1):
        parser.error("rounds and pair-limit must be positive")
    if args.max_corpus_mib is not None and args.max_corpus_mib < 1:
        parser.error("max-corpus-mib must be positive")
    if args.device != "cpu" and not (args.scatter_library and args.scatter_library.is_file()):
        parser.error("Ascend replay requires the built SuperLoad AIV scatter library")
    if args.device == "cpu" and args.scatter_library:
        parser.error("AIV scatter requires an Ascend device")
    workloads = {}
    for path in args.plan:
        plan = json.loads(path.read_bytes())
        name = path.parent.name
        pairs = plan["pairs"]
        if name in workloads or plan["schema"] != 1 or plan["page_bytes"] != PAGE_BYTES or not pairs:
            parser.error(f"expected distinct public plans with {PAGE_BYTES}-byte pages: {path}")
        if args.pair_limit is not None:
            pairs = sorted(pairs, key=lambda pair: len(pair["small"]) + len(pair["large"]))[:args.pair_limit]
        workloads[name] = pairs
    args.output.mkdir(parents=True, exist_ok=False)
    args.data_dir = args.data_dir or args.output
    args.data_dir.mkdir(parents=True, exist_ok=True)
    if args.device != "cpu":
        require_idle(args.output)
    rng = Random(20261207)
    records = []
    verified = {}
    with (args.output / "windows.jsonl").open("x", buffering=1, encoding="utf-8") as log:
        for name, pairs in workloads.items():
            offset = verified[name] = 0
            for batch in corpus_batches(pairs, args.max_corpus_mib, args.arm):
                rows, checked = measure(name, batch, log, args, rng, offset)
                records.extend(rows)
                verified[name] += checked
                offset += len(batch)
    result = {"device": args.device, "io": args.io, "page_bytes": PAGE_BYTES, "stripe_bytes": STRIPE_BYTES,
              "stripe_tokens": STRIPE_TOKENS, "overwrite": "synthetic first stripe", "coverage": args.coverage,
              "file_offsets": "compact-preserving-adjacency" if args.device == "cpu" else "public-plan",
              "max_corpus_mib": args.max_corpus_mib,
              "arms": args.arm, "materialized_corpus_bytes_per_page": corpus_bytes_per_page(args.arm),
              "hybrid_sidecar_bytes_per_page": STRIPE_BYTES if HYBRID in args.arm else 0,
              "rounds": args.rounds, "pair_limit": args.pair_limit, "verified_nz_pages": verified,
              "summary": summarize(records, args.arm)}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
