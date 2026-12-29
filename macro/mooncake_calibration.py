"""Measure read costs for the shared Mooncake serving setup."""

import json
import os
from bisect import bisect_left, bisect_right
from collections import defaultdict
from math import ceil, expm1, isfinite
from pathlib import Path
from statistics import median
from time import perf_counter_ns


CANDIDATES = (2, 4, 8, 16)
TAIL_PROBABILITY = 0.01
MAX_CONFIGURATIONS = 6
SHORT_RELOAD_PAGES = 4
LARGE_RELOAD_MIN_PAGES = 16
SELECTION_SCHEMA = "mooncake-risk-selection-v4"


def install_read_observer(path):
    from superload.runtime import ReloadScheduler

    enqueue = ReloadScheduler._enqueue

    def observe(scheduler, stage, chunk, executor, work, *args):
        if stage != "read":
            return enqueue(scheduler, stage, chunk, executor, work, *args)

        submitted = perf_counter_ns()
        row = {
            "request_id": chunk.request.request_id,
            "arrival_ns": chunk.request.submitted_ns,
            "issued_ns": submitted,
            "pages": chunk.end - chunk.begin,
            "remaining_pages": len(chunk.request.pages) - chunk.begin,
            "low": scheduler._is_short(chunk.request),
            "chunk_decision": getattr(chunk, "chunk_decision", None),
        }

        def measured(*work_args):
            result = work(*work_args)
            row.update(read_ns=perf_counter_ns() - submitted, storage_bytes=result["storage_bytes"])
            with Path(f"{path}.{os.getpid()}.jsonl").open("a", encoding="utf-8") as log:
                print(json.dumps(row), file=log)
            return result

        return enqueue(scheduler, stage, chunk, executor, measured, *args)

    ReloadScheduler._enqueue = observe


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[ceil(fraction * len(ordered)) - 1]


def build_candidates(records, *, read_workers=1):
    from superload.runtime import ReadChunkPolicy

    samples = defaultdict(list)
    low_reads = defaultdict(dict)
    high_reads = defaultdict(list)
    for row in records:
        if row["storage_bytes"]:
            samples[row["pages"]].append(row["read_ns"])
        replay = row["replay"]
        if row["low"]:
            first = (row["issued_ns"], row["arrival_ns"])
            key = row["request_id"]
            low_reads[replay][key] = min(first, low_reads[replay].get(key, first))
        elif row["storage_bytes"]:
            high_reads[replay].append((row["issued_ns"], row["remaining_pages"]))
    if CANDIDATES[0] not in samples or CANDIDATES[-1] not in samples:
        raise ValueError("baseline replay must observe both the 2- and 16-page SSD reads")
    fallback = max(max(values) for values in samples.values())
    upper_ns = tuple(percentile(samples[size], 1 - TAIL_PROBABILITY) if size in samples else fallback
                     for size in range(1, CANDIDATES[-1] + 1))
    gaps = {offset: [] for offset in (1, 2, 4)}
    opportunities = []
    for replay, reads in sorted(high_reads.items()):
        arrivals = sorted(arrived for _, arrived in low_reads[replay].values())
        started = sorted(issued for issued, _ in low_reads[replay].values())
        for offset, samples_for_offset in gaps.items():
            samples_for_offset.extend(right - left for left, right in zip(arrivals, arrivals[offset:])
                                      if right > left)
        for issued, remaining in sorted(reads):
            arrived = bisect_right(arrivals, issued)
            if arrived == bisect_right(started, issued):
                opportunities.append((issued, remaining, arrivals, arrived))
    histories = sorted({int(median(gaps_at_offset)) for gaps_at_offset in gaps.values() if gaps_at_offset})
    if not histories or not opportunities:
        raise ValueError("baseline replay needs distinct low arrivals and uncontended high read submissions")

    bounds = sorted({upper_ns[pages - 1] for pages in CANDIDATES})
    budgets = sorted(set(bounds).union((left + right) // 2 for left, right in zip(bounds, bounds[1:])))
    unique = {}
    for history in histories:
        decision_inputs = [(remaining, arrived - bisect_left(arrivals, issued - history))
                           for issued, remaining, arrivals, arrived in opportunities]
        for budget in budgets:
            risks = [TAIL_PROBABILITY - expm1(-count * max(upper_ns[min(pages, left) - 1] - budget, 0) / history)
                     for left, count in decision_inputs for pages in CANDIDATES]
            elevated = [risk for risk in risks if risk > TAIL_PROBABILITY]
            epsilons = {TAIL_PROBABILITY} | {
                percentile(elevated, fraction) for fraction in (0.25, 0.5, 0.75) if elevated
            }
            for epsilon in sorted(value for value in epsilons if value < 1):
                policy = ReadChunkPolicy(CANDIDATES, upper_ns, history, budget, epsilon, TAIL_PROBABILITY,
                                         read_workers=read_workers)
                behavior = tuple(policy.select(left, False, count)[0] for left, count in decision_inputs)
                unique.setdefault(behavior, policy)

    configs = list(unique.values())
    if len(configs) > MAX_CONFIGURATIONS:
        configs = [configs[i * (len(configs) - 1) // (MAX_CONFIGURATIONS - 1)]
                   for i in range(MAX_CONFIGURATIONS)]
    return {
        "candidates": [policy.to_config() for policy in configs],
        "read_workers": read_workers,
        "short_reload_pages": SHORT_RELOAD_PAGES,
        "large_reload_min_pages": LARGE_RELOAD_MIN_PAGES,
        "samples_by_pages": {pages: len(values) for pages, values in sorted(samples.items())},
        "upper_ns": upper_ns,
        "distinct_baseline_behaviors": len(unique),
        "low_read_requests": sum(map(len, low_reads.values())),
        "missing_size_fallback_ns": fallback,
        "missing_sizes": [size for size in range(1, CANDIDATES[-1] + 1) if size not in samples],
    }


def reload_cohorts(rows, *, require_both=True):
    groups = {"low": [], "high": []}
    for row in rows:
        pages = row.get("reloaded_blocks")
        if pages is None and row["kv_ready_ms"] is not None:
            raise ValueError(f"{row['case_id']}: missing submitted reload page count")
        if pages is None:
            continue
        if 1 <= pages <= SHORT_RELOAD_PAGES:
            groups["low"].append(row["case_id"])
        elif pages >= LARGE_RELOAD_MIN_PAGES:
            groups["high"].append(row["case_id"])
    if require_both and not all(groups.values()):
        raise ValueError(f"fixed replay needs both reload groups (1–{SHORT_RELOAD_PAGES} and "
                         f"at least {LARGE_RELOAD_MIN_PAGES} pages)")
    return groups


def measure_cohorts(rows, groups, deadlines=None):
    by_id = {row["case_id"]: row["kv_ready_ms"] for row in rows}
    measures = {}
    for name, cohort in groups.items():
        if not cohort:
            measures[name] = {"count": 0}
            continue
        valid = {case: by_id.get(case) for case in cohort}
        missing = [case for case, value in valid.items() if value is None or not isfinite(value) or value < 0]
        if missing:
            measures[name] = {"count": len(cohort), "missing_kv_ready": missing}
            continue
        values = list(valid.values())
        measures[name] = {"count": len(values), "p99_ms": percentile(values, 0.99)}
        if deadlines is not None:
            measures[name]["late"] = sum(value > deadlines[name] for value in values)
            measures[name]["late_fraction"] = measures[name]["late"] / len(values)
    return measures


def score_candidate(tag, config, rows, deadlines):
    cohorts = reload_cohorts(rows, require_both=False)
    return {"tag": tag, "config": config, "cohorts": cohorts,
            **measure_cohorts(rows, cohorts, deadlines)}


def select_candidate(evaluations):
    feasible = [row for row in evaluations
                if all("late" in row[group] and row[group]["late"] * 100 <= row[group]["count"]
                       for group in ("low", "high"))]
    return min(feasible, key=lambda row: (row["low"]["p99_ms"], row["high"]["p99_ms"], row["tag"]),
               default=None)
