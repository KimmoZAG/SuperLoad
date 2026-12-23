"""Replay disjoint Mooncake Tool & Agent windows on the storage-to-HBM path."""

import argparse
import json
from bisect import bisect_left, bisect_right
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from math import ceil, expm1
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
from time import perf_counter_ns, sleep

from superload import Ascend, ReloadScheduler
from superload.benchmark.prefix import CORPUS_SEED
from superload.dataset.corpus import generate, read_manifest
from superload.dataset.prefix import GEOMETRY, LARGE_MIN, PRIMARY, SMALL_MAX, read_trace, replay
from superload.hardware.preflight import require_idle
from superload.runtime import ReadChunkPolicy


MIB = 1 << 20
WINDOW_MS = 30_000
FIXED_PAGES = 8
CANDIDATES = (2, 4, FIXED_PAGES)
CONTINUOUS_16_WINDOWS_MS = {
    "calibration": (300_000, 540_000),
    "selection": (1_080_000, 1_560_000),
    "validation": (2_760_000, 3_120_000),
}
CONTINUOUS_12_VALIDATION_MS = {"validation": (1_830_000, 2_550_000)}
DELTA = 0.01
MAX_CONFIGURATIONS = 6


class MeasuredScheduler(ReloadScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reads = []

    def _enqueue(self, stage, chunk, executor, work, *args):
        if stage != "read":
            return super()._enqueue(stage, chunk, executor, work, *args)
        submitted = perf_counter_ns()

        def measured(*work_args):
            result = work(*work_args)
            self.reads.append({
                "request_id": chunk.request.request_id,
                "pages": chunk.end - chunk.begin,
                "submitted_ns": submitted,
                "finished_ns": perf_counter_ns(),
                "decision": chunk.chunk_decision,
            })
            return result

        return super()._enqueue(stage, chunk, executor, measured, *args)


def make_windows(trace, intervals=None):
    digest, total, timestamps = read_trace(trace, warmup=100)
    splits = {phase: {} for phase in intervals or ("calibration", "selection", "validation")}

    def record(timestamp, pages_by_request):
        bucket = timestamp // WINDOW_MS
        if intervals:
            for phase, (start_ms, end_ms) in intervals.items():
                if start_ms <= timestamp < end_ms:
                    bucket = start_ms // WINDOW_MS
                    break
            else:
                return
        else:
            phase = "calibration" if bucket < 30 else "selection" if bucket < 60 else "validation"
            if phase != "calibration" and bucket % 3 == 2:
                return
        batch = [pages for pages in pages_by_request if pages]
        if batch:
            splits[phase].setdefault(bucket, []).append((timestamp, batch))

    caps = tuple(gib * (1 << 30) // GEOMETRY.page_bytes for gib in PRIMARY)
    replay(timestamps, caps, 100, 0, record_reloads=record)
    return digest, total, splits


def group(pages):
    if pages <= SMALL_MAX:
        return "low"
    return "high" if pages >= LARGE_MIN else "background"


def window_plan(splits):
    return {
        phase: [{
            "start_ms": bucket * WINDOW_MS,
            "low": sum(group(len(p)) == "low" for _, batch in batches for p in batch),
            "high": sum(group(len(p)) == "high" for _, batch in batches for p in batch),
            "file_bytes": len({page for _, batch in batches for p in batch for page in p}) * GEOMETRY.page_bytes,
        } for bucket, batches in windows.items()]
        for phase, windows in splits.items()
    }


def measure_window(device, path, base, bucket, batches, mapping, policy, *, buffer_pages=FIXED_PAGES):
    width = GEOMETRY.page_bytes
    region = 0
    queued = []
    low_due = []
    elapsed_ns = 0
    if isinstance(policy, int):
        chunk_pages = short_chunk_pages = policy
        policy = None
    else:
        chunk_pages = FIXED_PAGES if policy is None else policy.candidates[-1]
        short_chunk_pages = SMALL_MAX
    with MeasuredScheduler(
        path, geometry=GEOMETRY, device=device, io="direct", read_workers=1,
        chunk_pages=chunk_pages, short_chunk_pages=short_chunk_pages, short_pages=SMALL_MAX,
        buffer_count=3, buffer_pages=buffer_pages, priority_burst=4, read_chunk_policy=policy,
    ) as scheduler:
        start = perf_counter_ns()
        for timestamp, requests in batches:
            due = start + (timestamp - bucket * WINDOW_MS) * 1_000_000
            loads = []
            for request in requests:
                loads.append((tuple(mapping[page] for page in request), base + region * width))
                region += len(request)
            delay = due - perf_counter_ns()
            if delay > 0:
                sleep(delay / 1e9)
            futures = scheduler.submit_batch(loads)
            for (pages, dest), future in zip(loads, futures, strict=True):
                cohort = group(len(pages))
                queued.append((due, cohort, pages, dest, future))
                if cohort == "low":
                    low_due.append(due)
        rows = []
        for due, cohort, pages, _, future in queued:
            result = future.result(timeout=120)
            if result.storage_bytes != len(pages) * width or result.bytes_copied != len(pages) * width:
                raise RuntimeError("reloaded bytes differ from the public window plan")
            elapsed_ns = max(elapsed_ns, result.ready_ns - start)
            rows.append({
                "request_id": result.request_id, "group": cohort, "pages": len(pages),
                "due_ns": due, "submitted_ns": result.submitted_ns, "ready_ns": result.ready_ns,
                "ready_ms": result.ready_ms, "read_calls": result.read_calls,
            })
        reads = scheduler.reads
    with path.open("rb") as source:
        for _, _, pages, address, _ in (queued[0], queued[-1]):
            for position, page in ((0, pages[0]), (len(pages) - 1, pages[-1])):
                source.seek(page * width)
                if device.download(address + position * width, width) != source.read(width):
                    raise RuntimeError("HBM readback differs from the on-disk page")
    for read in reads:
        pos = bisect_right(low_due, read["submitted_ns"])
        read["crosses_next_low_batch"] = pos < len(low_due) and low_due[pos] < read["finished_ns"]
    return {"requests": rows, "reads": reads, "elapsed_ns": elapsed_ns, "readback_checks": 4}


@contextmanager
def window_corpus(output, bucket, page_count, *, reuse=False):
    needed = page_count * GEOMETRY.page_bytes
    old = list(output.glob(f"kv-{bucket}-*")) if reuse else []
    if old:
        if len(old) != 1 or old[0].is_symlink() or not old[0].is_dir():
            raise RuntimeError(f"ambiguous saved corpus for window {bucket}")
        directory = old[0]
        path = directory / "page-first.bin"
        manifest = directory / "manifest.json"
        if (set(directory.iterdir()) != {path, manifest}
                or any(item.is_symlink() or not item.is_file() for item in (path, manifest))
                or path.stat().st_size != needed or read_manifest(directory) != (GEOMETRY, CORPUS_SEED)):
            raise RuntimeError(f"incomplete saved corpus for window {bucket}")
        yield path
        return
    if disk_usage(output).free < needed:
        raise RuntimeError(f"window {bucket} requires {needed / MIB:.0f} MiB of free disk")
    with TemporaryDirectory(prefix=f"kv-{bucket}-", dir=output) as work:
        directory = Path(work)
        generate(directory, GEOMETRY, CORPUS_SEED, page_count=page_count, layouts=("page-first",))
        yield directory / "page-first.bin"


def phase_measure(device, output, windows, configs, name, log, previous, *, buffer_pages=FIXED_PAGES):
    for bucket, batches in windows.items():
        pending = [(label, policy) for label, policy in configs.items() if (name, bucket, label) not in previous]
        if not pending:
            continue
        keys = sorted({page for _, batch in batches for pages in batch for page in pages})
        mapping = {page: index for index, page in enumerate(keys)}
        needed = len(keys) * GEOMETRY.page_bytes
        target_bytes = sum(len(pages) for _, batch in batches for pages in batch) * GEOMETRY.page_bytes
        with window_corpus(output, bucket, len(keys), reuse=buffer_pages > FIXED_PAGES) as path, \
                device.allocate(target_bytes) as base:
            rotation = bucket % len(pending)
            for label, policy in pending[rotation:] + pending[:rotation]:
                print(f"{name} window={bucket} config={label} file_mib={needed / MIB:.0f}", flush=True)
                measured = measure_window(device, path, base, bucket, batches, mapping, policy,
                                          buffer_pages=buffer_pages)
                key = name, bucket, label
                log.write(json.dumps({"phase": name, "bucket": bucket, "config": label, **measured}) + "\n")
                log.flush()
                previous[key] = measured
                print(f"{name} window={bucket} config={label} complete n={len(measured['requests'])}", flush=True)


def percentile(values, fraction):
    values = sorted(values)
    return values[ceil(len(values) * fraction) - 1]


def summary(previous, phase, label, deadlines=None):
    data = [value for (stage, _, name), value in previous.items() if stage == phase and name == label]
    requests = [row for window in data for row in window["requests"]]
    reads = [read for window in data for read in window["reads"]]
    result = {
        "windows": len(data), "read_submissions": len(reads),
        "contention_shrinks": sum(r["decision"] == "contention" for r in reads),
        "risk_shrinks": sum(r["decision"] == "risk-shrink" for r in reads),
        "risk_fallbacks": sum(r["decision"] == "risk-fallback" for r in reads),
        "reads_crossing_next_low_batch": sum(r["crosses_next_low_batch"] for r in reads),
        "trace_mib_per_s": (
            sum(r["pages"] for r in requests) * GEOMETRY.page_bytes / MIB * 1e9
            / sum(window["elapsed_ns"] for window in data)
        ),
    }
    for cohort in ("low", "high"):
        latencies = [row["ready_ms"] for row in requests if row["group"] == cohort]
        stats = {"count": len(latencies), "p99_ms": percentile(latencies, 0.99)}
        if deadlines is not None:
            stats["attainment"] = sum(t <= deadlines[cohort] for t in latencies) / len(latencies)
        result[cohort] = stats
    return result


def choose_grid(previous, candidates=CANDIDATES):
    data = [r for (phase, _, _), r in previous.items() if phase == "calibration"]
    max_pages = candidates[-1]
    samples = {size: [] for size in range(1, max_pages + 1)}
    decision_inputs = []
    for window in data:
        reads = window["reads"]
        low_rows = [r for r in window["requests"] if r["group"] == "low"]
        low_ids = {r["request_id"] for r in low_rows}
        low_times = sorted(r["submitted_ns"] for r in low_rows)
        low_first_reads = {}
        for read in reads:
            if read["request_id"] in low_ids:
                low_first_reads.setdefault(read["request_id"], read["submitted_ns"])
        for read in reads:
            submitted = read["submitted_ns"]
            samples[read["pages"]].append(read["finished_ns"] - submitted)
            if read["request_id"] in low_ids:
                continue
            low_waiting = any(r["submitted_ns"] <= submitted < low_first_reads[r["request_id"]]
                              for r in low_rows)
            if not low_waiting:
                decision_inputs.append((submitted, low_times))
    upper_ns = tuple(percentile(samples[size], 1 - DELTA) if samples[size] else
                     max(max(t) for t in samples.values() if t) for size in samples)
    # Each window has a separate clock origin and an empty scheduler history.
    # Estimate window lengths from within-window low-request intervals only.
    spans = {k: [] for k in (1, 2, 4)}
    for window in data:
        arrivals = [r["due_ns"] for r in window["requests"] if r["group"] == "low"]
        for k in spans:
            spans[k].extend(b - a for a, b in zip(arrivals, arrivals[k:]) if b > a)
    histories = sorted({percentile(offsets, 0.5) for offsets in spans.values() if offsets})
    if not histories:
        raise RuntimeError("no distinct low-arrival timestamps for calibration")
    budgets = sorted({upper_ns[b - 1] for b in candidates})
    budgets = sorted(set(budgets).union((a + b) // 2 for a, b in zip(budgets, budgets[1:])))
    unique = {}
    for h in histories:
        arrival_counts = [bisect_right(times, now) - bisect_left(times, now - h)
                          for now, times in decision_inputs]
        for d in budgets:
            score = [DELTA - expm1(-n * max(upper_ns[b - 1] - d, 0) / h)
                     for n in arrival_counts for b in candidates]
            epsilons = {DELTA} | {percentile(score, q) for q in (0.25, 0.50, 0.75) if score}
            for epsilon in sorted(e for e in epsilons if e < 1):
                config = ReadChunkPolicy(candidates, upper_ns, h, d, epsilon, DELTA)
                behavior = tuple(config.select(max_pages, False, n)[0] for n in arrival_counts)
                unique.setdefault(behavior, config)
    configs = list(unique.values())
    if len(configs) > MAX_CONFIGURATIONS:
        configs = [configs[i * (len(configs) - 1) // (MAX_CONFIGURATIONS - 1)]
                   for i in range(MAX_CONFIGURATIONS)]
    return configs, {str(b): {"count": len(samples[b]), "upper_ns": upper_ns[b - 1]} for b in samples}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def load_selected_policy(path):
    reference = json.loads(path.read_bytes())
    selected = reference["selected"]
    if selected is None or selected in {"fixed2", "fixed16"}:
        raise ValueError("summary must identify a selected dynamic configuration")
    if "frozen_config" in reference:
        params = reference["frozen_config"]
    elif reference.get("selection_met_high_slo"):
        params = reference["candidates"][selected]
    else:
        raise ValueError("selection summary must contain a policy that passed the high-load SLO")
    policy = ReadChunkPolicy(**{
        **params, "candidates": tuple(params["candidates"]), "upper_ns": tuple(params["upper_ns"]),
    })
    if policy.candidates != (*CANDIDATES, 16):
        raise ValueError("expected a frozen 2, 4, 8, 16-page policy")
    return selected, policy, reference["deadlines_ms"]


def validation_summary(previous, config, deadlines, *, include_block_sizes=True):
    metrics = summary(previous, "validation", config, deadlines)
    if include_block_sizes:
        metrics["read_block_sizes"] = dict(sorted(Counter(
            read["pages"] for (phase, _, label), measurement in previous.items()
            if phase == "validation" and label == config for read in measurement["reads"]
        ).items()))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--plan-only", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--continuous-16", action="store_true",
                       help="Select with a 16-page cap and compare three policies in one continuous holdout")
    modes.add_argument("--validate-12-with", type=Path, metavar="SUMMARY_JSON",
                       help="Use a selection or frozen benchmark summary for the 12-minute holdout")
    args = parser.parse_args()
    intervals = CONTINUOUS_16_WINDOWS_MS if args.continuous_16 else None
    if args.validate_12_with:
        intervals = CONTINUOUS_12_VALIDATION_MS
    digest, total, splits = make_windows(args.trace, intervals)
    plan = {"trace_sha256": digest, "source_requests": total, "page_bytes": GEOMETRY.page_bytes,
            "window_ms": WINDOW_MS, "splits": window_plan(splits)}
    candidates = CANDIDATES
    calibration = {"fixed8": None}
    if intervals:
        candidates = (*CANDIDATES, 16)
        calibration = {"fixed16": 16}
        plan["continuous_intervals_ms"] = {
            phase: list(bounds) for phase, bounds in intervals.items()
        }
        plan["chunk_candidates"] = list(candidates)
        for phase, windows in splits.items():
            if len(windows) != 1:
                raise RuntimeError(f"expected one continuous {phase} window")
            for spec, batches in zip(plan["splits"][phase], windows.values(), strict=True):
                spec["target_bytes"] = GEOMETRY.page_bytes * sum(
                    len(pages) for _, batch in batches for pages in batch
                )
    if args.validate_12_with:
        winner, frozen, deadlines = load_selected_policy(args.validate_12_with)
        plan["frozen_config"] = json.loads(json.dumps(asdict(frozen)))
        plan["frozen_name"] = winner
        plan["deadlines_ms"] = deadlines
    buffer_pages = candidates[-1]
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_bytes()) != plan:
        raise RuntimeError("cannot resume with a different replay plan")
    write_json(plan_path, plan)
    if args.plan_only:
        return
    events = args.output / "windows.jsonl"
    previous = {}
    if events.exists():
        for line in events.read_bytes().splitlines():
            row = json.loads(line)
            previous[row["phase"], row["bucket"], row["config"]] = row
    require_idle(args.output)
    with Ascend(args.device) as device, events.open("a", encoding="utf-8") as log:
        if args.validate_12_with:
            validation = {"fixed2": 2, winner: frozen, "fixed16": 16}
            phase_measure(device, args.output, splits["validation"], validation, "validation", log, previous,
                          buffer_pages=buffer_pages)
            result = {"deadlines_ms": deadlines, "selected": winner, "frozen_config": asdict(frozen),
                      "validation": {name: validation_summary(previous, name, deadlines) for name in validation}}
            write_json(args.output / "summary.json", result)
            print(json.dumps(result, indent=2), flush=True)
            return
        phase_measure(device, args.output, splits["calibration"], calibration, "calibration", log, previous,
                      buffer_pages=buffer_pages)
        baseline = summary(previous, "calibration", next(iter(calibration)))
        deadlines = {cohort: baseline[cohort]["p99_ms"] for cohort in ("low", "high")}
        grid, estimates = choose_grid(previous, candidates)
        configs = {f"pi{i}": policy for i, policy in enumerate(grid)}
        result = {"deadlines_ms": deadlines, "read_bounds": estimates, "calibration": baseline,
                  "candidates": {name: asdict(policy) for name, policy in configs.items()}}
        write_json(args.output / "summary.json", result)
        phase_measure(device, args.output, splits["selection"], configs, "selection", log, previous,
                      buffer_pages=buffer_pages)
        result["selection"] = {name: summary(previous, "selection", name, deadlines) for name in configs}
        feasible = [name for name, stats in result["selection"].items() if stats["high"]["attainment"] >= 0.99]
        winner = min(feasible, key=lambda name: result["selection"][name]["low"]["p99_ms"], default=None)
        result["selected"] = winner
        validation = {"fixed8": None}
        if args.continuous_16:
            evaluated = winner
            if evaluated is None:
                evaluated = min(configs, key=lambda name: (
                    -result["selection"][name]["high"]["attainment"],
                    result["selection"][name]["low"]["p99_ms"],
                ))
            result["evaluated_dynamic"] = evaluated
            result["selection_met_high_slo"] = winner is not None
            validation = {"fixed2": 2, evaluated: configs[evaluated], "fixed16": 16}
        elif winner is not None:
            validation[winner] = configs[winner]
        write_json(args.output / "summary.json", result)
        phase_measure(device, args.output, splits["validation"], validation, "validation", log, previous,
                      buffer_pages=buffer_pages)
        result["validation"] = {
            name: validation_summary(previous, name, deadlines, include_block_sizes=args.continuous_16)
            for name in validation
        }
    write_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
