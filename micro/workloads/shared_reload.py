"""Replay immutable KV extents from a timestamped public serving plan."""
import argparse
import ctypes as C
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns, sleep

from superload import Ascend, Geometry, ReloadScheduler
from superload.integrations.prefix_store import PrefixStore


class _MemLocation(C.Structure):
    _fields_ = [("id", C.c_uint32), ("type", C.c_int)]


class _MemcpyBatchAttr(C.Structure):
    _fields_ = [("dstLoc", _MemLocation), ("srcLoc", _MemLocation), ("reserved", C.c_uint8 * 16)]


def select_pairs(plan, store, limit):
    rows = sorted((request for session in plan["sessions"] for request in session["requests"]
                   if request["trace_ordinal"] >= plan["trace_warmup_requests"]),
                  key=lambda request: (request["arrival_ms"], request["trace_ordinal"]))
    alias_path = store.manifest.parent / "native-page-aliases.json"
    aliases = store.read_native_aliases() if alias_path.exists() else {}
    demands = []
    for request in rows:
        extent = store.match(request["token_ids"])
        if extent and extent.blocks <= 24:
            pages = tuple(aliases.get(page, page)
                          for page in range(extent.first_page, extent.first_page + extent.blocks))
            demands.append((request["arrival_ms"], request["trace_ordinal"], pages))
    candidates = []
    for i, earlier in enumerate(demands):
        for later in demands[i + 1:]:
            gap = later[0] - earlier[0]
            if gap > 250:
                break
            if set(earlier[2]).intersection(later[2]):
                low_after_high = (len(earlier[2]) * store.page_bytes >= (128 << 20)
                                  and (8 << 20) <= len(later[2]) * store.page_bytes <= (32 << 20))
                candidates.append((not low_after_high, gap, earlier, later))
    selected = []
    used = set()
    for _, gap, earlier, later in sorted(candidates):
        if earlier[1] in used or later[1] in used:
            continue
        selected.append((gap, earlier, later))
        used.update((earlier[1], later[1]))
        if len(selected) == limit:
            break
    if not selected:
        raise ValueError("no public-trace request pair matched the shared-page selection")
    return selected, len(candidates), len(demands)


def p95(values):
    if values:
        return sorted(values)[math.ceil(len(values) * 0.95) - 1]
    return None


def run_pair(device, scheduler, snapshot, widths, base, capacity, pair, *, verify):
    gap, first, second = pair
    page_bytes = snapshot.page_bytes
    plane_bases = []
    address = base
    for width in widths:
        plane_bases.append(address)
        address += capacity * width

    def destinations(pages, start):
        return tuple(tuple((plane + (start + i) * width, width)
                           for plane, width in zip(plane_bases, widths, strict=True))
                     for i in range(len(pages)))

    left = destinations(first[2], 0)
    right = destinations(second[2], len(left))
    if verify:
        allocation_size = capacity * page_bytes
        device.call("aclrtMemset", base, allocation_size, 0xA5, allocation_size)
    start = perf_counter_ns()
    d = scheduler.submit_scattered(first[2], left)
    target = start + round(gap * 1e6)
    remaining = target - perf_counter_ns()
    if remaining > 0:
        sleep(remaining / 1e9)
    c = scheduler.submit_scattered(second[2], right)
    reloads = [d.result(90), c.result(90)]
    if verify:
        with snapshot.file.open("rb") as source:
            for (request, spans) in ((first, left), (second, right)):
                for page, target_spans in zip(request[2], spans, strict=True):
                    expected = os.pread(source.fileno(), page_bytes, page * page_bytes)
                    for dst, width in target_spans:
                        if device.download(dst, width) != expected[:width]:
                            raise AssertionError("HBM content differs from the public-workload snapshot")
                        expected = expected[width:]
    return {
        "trace_ordinals": [first[1], second[1]],
        "planned_gap_ms": gap,
        "ready_ms": [result.ready_ms for result in reloads],
        "pair_ms": (max(result.ready_ns for result in reloads) - reloads[0].submitted_ns) / 1e6,
        "events": [asdict(result) for result in reloads],
    }


def summarize(rows, page_bytes):
    page_results = [event for window in rows for event in window["events"]]
    latencies = [latency for window in rows for latency in window["ready_ms"]]
    low = [latency for window in rows
           for event, latency in zip(window["events"], window["ready_ms"], strict=True)
           if (8 << 20) <= event["pages"] * page_bytes <= (32 << 20)]
    hbm_bytes = sum(event["bytes_copied"] for event in page_results)
    return {
        "windows": len(rows),
        "median_ready_ms": median(latencies),
        "p95_ready_ms": p95(latencies),
        "low_reload_requests": len(low),
        "low_reload_p95_ready_ms": p95(low),
        "median_pair_ms": median(window["pair_ms"] for window in rows),
        "storage_bytes": sum(event["storage_bytes"] for event in page_results),
        "read_calls": sum(event["read_calls"] for event in page_results),
        "shared_read_pages": sum(event["shared_read_pages"] for event in page_results),
        "shared_upload_bytes": sum(event["shared_upload_bytes"] for event in page_results),
        "hbm_bytes": hbm_bytes,
    }


def install_direct_dma(device, scatter, *, batch):
    handle, size = C.c_void_p, C.c_size_t
    if batch:
        device.lib.aclrtMemcpyBatchAsync.argtypes = [
            C.POINTER(handle), C.POINTER(size), C.POINTER(handle), C.POINTER(size), size,
            C.POINTER(_MemcpyBatchAttr), C.POINTER(size), size, C.POINTER(size), handle,
        ]
        attributes = _MemcpyBatchAttr(_MemLocation(device.device, 1), _MemLocation(0, 0))
        first_index = size(0)
    else:
        device.lib.aclrtMemcpyAsync.argtypes = [handle, size, handle, size, C.c_int, handle]

    def submit(source, *targets, mapped_source):
        if mapped_source is None:
            raise RuntimeError("direct DMA comparison requires registered host staging")
        spans = []
        for pages in targets:
            cursor = source
            for page in pages:
                for target, length in page:
                    spans.append((target, cursor, length))
                    cursor += length
        try:
            if batch:
                count = len(spans)
                destinations, sources, lengths = zip(*spans, strict=True)
                dsts = (handle * count)(*destinations)
                srcs = (handle * count)(*sources)
                sizes = (size * count)(*lengths)
                failed = size(-1)
                device.call("aclrtMemcpyBatchAsync", dsts, sizes, srcs, sizes, count, C.byref(attributes),
                            C.byref(first_index), 1, C.byref(failed), scatter._stream)
            else:
                for target, origin, length in spans:
                    device.call("aclrtMemcpyAsync", target, length, origin, length, 1, scatter._stream)
        finally:
            scatter._synchronize()
        return True

    scatter.upload = submit
    scatter.upload_shared = submit


def observe_scatter(scatter, copies, *, stage_single, stage_shared, direct_dma, require_mapped=False):
    upload = scatter.upload
    upload_shared = scatter.upload_shared

    def record(source, pages, *, mapped_source):
        if require_mapped and mapped_source is None:
            raise RuntimeError("reuse comparison requires mapped DRAM in both modes")
        if stage_single:
            mapped_source = None
        start = perf_counter_ns()
        copied = upload(source, pages, mapped_source=mapped_source)
        elapsed = perf_counter_ns() - start
        path = direct_dma or ("single" if mapped_source is None else "single_mapped")
        copies.append({"path": path, "pages": len(pages), "targets": 1,
                       "segments": sum(map(len, pages)), "ns": elapsed, "copied": copied})
        return copied

    def record_shared(source, first, second, *, mapped_source):
        if require_mapped and mapped_source is None:
            raise RuntimeError("reuse comparison requires mapped DRAM in both modes")
        if stage_shared:
            mapped_source = None
        start = perf_counter_ns()
        copied = upload_shared(source, first, second, mapped_source=mapped_source)
        elapsed = perf_counter_ns() - start
        path = direct_dma or ("staged" if mapped_source is None else "mapped")
        copies.append({"path": path, "pages": len(first), "targets": 2,
                       "segments": sum(map(len, first)) + sum(map(len, second)),
                       "ns": elapsed, "copied": copied})
        return copied

    scatter.upload = record
    scatter.upload_shared = record_shared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--scatter", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=16)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-direct-dma", action="store_true",
                            help="compare mapped AIV with batched and individually queued DMA to final HBM addresses")
    comparison.add_argument("--compare-aiv-reuse", action="store_true",
                            help="compare the same mapped AIV path with independent reads and with reuse")
    parser.add_argument("--compare-aiv-staging", action="store_true")
    parser.add_argument("--legacy-scatter", type=Path,
                        help="compare against the original one-page AIV path with this library")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    if plan.get("arrival_mode") != "trace":
        raise ValueError("the benchmark requires original trace timestamps")
    manifest = json.loads((args.store / "manifest.json").read_bytes())
    snapshot = PrefixStore(args.store, model=manifest["model"], block_size=plan["block_size"], indexed=True)
    pairs, candidates, requests = select_pairs(plan, snapshot, args.pairs)
    page_bytes = snapshot.page_bytes
    widths = tuple(plane[3] for plane in snapshot.layout)
    assert sum(widths) == page_bytes
    modes = ("baseline", "shared_reads", "shared_reads_and_aiv")
    if args.compare_direct_dma:
        modes = ("shared_reads_and_aiv", "direct_dma_batch", "direct_dma_queued")
    elif args.compare_aiv_reuse:
        modes = ("aiv_without_reuse", "shared_reads_and_aiv")
    if args.compare_aiv_staging:
        modes += ("shared_reads_and_aiv_staged_single", "shared_reads_and_aiv_staged")
    if args.legacy_scatter:
        modes += ("legacy_aiv",)
    data = {mode: [] for mode in modes}
    capacity = max(len(first[2]) + len(second[2]) for _, first, second in pairs)
    geometry = Geometry(layers=1, heads=1, head_dim=1, tokens=page_bytes // 2, dtype_bytes=1)
    print(f"snapshot={snapshot.model} page_bytes={page_bytes}; selected={len(pairs)} "
          f"candidate_pairs={candidates}; snapshot_hits_within_size_limit={requests}", flush=True)
    with Ascend(args.device) as device, device.allocate(capacity * page_bytes) as base:
        device.lib.aclrtMemset.argtypes = [C.c_void_p, C.c_size_t, C.c_int, C.c_size_t]
        for repeat in range(args.repeats):
            for cycle in range(len(modes)):
                mode = modes[(repeat + cycle) % len(modes)]
                library = args.legacy_scatter if mode == "legacy_aiv" else args.scatter
                direct_dma = mode.startswith("direct_dma")
                no_reuse = mode == "aiv_without_reuse"
                with ReloadScheduler(snapshot.file, geometry=geometry, device=device, io="direct",
                                     chunk_pages=4, min_chunk_pages=1, short_chunk_pages=1,
                                     short_pages=max(1, (32 << 20) // page_bytes),
                                     buffer_pages=8, buffer_count=3,
                                     share_reads=mode != "baseline", share_h2d="aiv" in mode or direct_dma,
                                     device_scatter_library=library,
                                     device_scatter_pages=4) as scheduler:
                    copies = []
                    if no_reuse:
                        # Keep the mapped staging established at entry. Turn off
                        # both kinds of sharing before the first request arrives.
                        scheduler._live_reads = None
                        scheduler._share_h2d = False
                    if direct_dma:
                        install_direct_dma(device, scheduler._device_scatter, batch=mode == "direct_dma_batch")
                    observe_scatter(scheduler._device_scatter, copies,
                                    stage_single=mode != "shared_reads_and_aiv" and not (direct_dma or no_reuse),
                                    stage_shared=mode.endswith("_staged"), direct_dma=mode if direct_dma else None,
                                    require_mapped=mode in ("aiv_without_reuse", "shared_reads_and_aiv")
                                    and args.compare_aiv_reuse)
                    if mode == "legacy_aiv":
                        take_shared_upload = scheduler._take_shared_upload

                        def one_page_only(chunk, staged):
                            if chunk.end - chunk.begin == 1:
                                take_shared_upload(chunk, staged)

                        scheduler._take_shared_upload = one_page_only
                    for i, pair in enumerate(pairs):
                        small = max(len(request[2]) for request in pair[1:]) * page_bytes <= (32 << 20)
                        row = run_pair(device, scheduler, snapshot, widths, base, capacity,
                                       pair, verify=repeat == 0 and (i == 0 or small))
                        if direct_dma:
                            # The scheduler groups the two writes but DMA still reads each source twice.
                            for event in row["events"]:
                                event["shared_upload_bytes"] = 0
                        row["copies"] = copies[:]
                        copies.clear()
                        data[mode].append(row)
                print(f"repeat={repeat + 1} mode={mode} {summarize(data[mode], page_bytes)}", flush=True)
    shared_copies = [copy for rows in data.values() for row in rows for copy in row["copies"] if copy["copied"]]
    result = {"dataset": plan["dataset"], "model": snapshot.model, "page_bytes": page_bytes,
              "repeats": args.repeats, "selected_pairs": len(pairs), "candidate_pairs": candidates,
              "arrival_cap_ms": 250, "matched_extent_max_pages": 24,
              "segments_per_page": len(widths),
              "paired_aiv_launches_via_hbm_staging": sum(copy["path"] == "staged" for copy in shared_copies),
              "paired_aiv_launches_via_mapped_dram": sum(copy["path"] == "mapped" for copy in shared_copies),
              "summary": {mode: summarize(rows, page_bytes) for mode, rows in data.items()},
              "results": data}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
