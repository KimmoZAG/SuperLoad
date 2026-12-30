"""Verify the published Qwen3-8B Mooncake replay table from its request archive."""

import json
from itertools import accumulate
from math import isclose
from pathlib import Path
import sys
from zipfile import ZipFile


FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parents[2]))

from macro.bailian_results import replay_cohort, replay_metrics
from macro.sharegpt_serving import split_warmup


METHODS = {
    "superload": "SuperLoad",
    "bidaw": "Bidaw",
    "strata-io": "Strata I/O",
    "lmcache": "LMCache",
}


def plan_cohorts(plan, warmup_count):
    return tuple({row["id"]: (row["prompt_tokens"], row["output_tokens"], row["arrival_ms"])
                  for session in phase for row in session["requests"]}
                 for phase in split_warmup(plan, warmup_count))


def check_historical():
    summary = json.loads((FOLDER / "summary.json").read_bytes())
    with ZipFile(FOLDER / "matched-replays.zip") as archive:
        plan = json.loads(archive.read("public-serving-plan.json"))
        plan["trace_timed_origin_ms"] = (summary["window_ms"][0]
                                         - plan["sessions"][0]["requests"][0]["source_timestamp_ms"])
        expected = plan_cohorts(plan, summary["warmup_requests"])
        for method, result in summary["results"].items():
            if result is None:
                continue
            record = json.loads(archive.read(result["source"]))
            (warmup,), (timed,) = record["warmup_trials"], record["trials"]
            if (replay_cohort(warmup), replay_cohort(timed)) != expected:
                raise ValueError(f"{method}: requests differ from the published replay plan")
            if (len(timed), max(row["output_tokens"] for row in timed),
                    sum(row["output_tokens"] for row in timed)) != (
                        summary["timed_requests"], summary["timed_output_cap"], summary["generated_tokens_per_run"]):
                raise ValueError(f"{method}: timed request counts differ from the summary")
            actual = replay_metrics(timed, tail_percentile=99)
            if any(not isclose(actual[key], value, rel_tol=1e-12) for key, value in result["metrics"].items()):
                raise ValueError(f"{method}: metrics differ from the summary")
            print("historical", method, json.dumps(result["metrics"]))


def paced_summary(archive):
    plan = json.loads(archive.read("public-serving-plan.json"))
    provenance = json.loads(archive.read("provenance.json"))
    warmup_count = plan["trace_warmup_requests"]
    expected = plan_cohorts(plan, warmup_count)
    tokens = sum(output for _, output, _ in expected[1].values())
    results = {}
    for method in METHODS:
        record = json.loads(archive.read(f"{method}.json"))
        warmup, timed = record["warmup"], record["timed"]
        if (replay_cohort(warmup), replay_cohort(timed)) != expected:
            raise ValueError(f"{method}: requests differ from the paced replay plan")
        metrics = replay_metrics(timed, tail_percentile=99)
        events = [(row["arrival_ms"], 1) for row in timed]
        events.extend((row["arrival_ms"] + row["ttft_ms"], -1) for row in timed)
        if method == "lmcache":
            counters = record["l2_completed"]
            pages = counters["measured"]["pages"] - counters["warmup"]["pages"]
            loads = counters["measured"]["loads"] - counters["warmup"]["loads"]
            if pages < 0 or loads < 0:
                raise ValueError("LMCache: L2 counters went backwards")
            ssd_bytes = pages * provenance["page_bytes"]
            ssd_requests = None if loads or pages else 0
        else:
            ssd_bytes = sum(row["storage_bytes"] for row in timed)
            ssd_requests = sum(row["storage_bytes"] > 0 for row in timed)
        results[method] = {key: metrics[key] for key in ("ttft_p99_ms", "tokens_per_s", "response_p99_ms")}
        results[method].update(peak_pending_first_token=max(accumulate(delta for _, delta in sorted(events))),
                               ssd_read_bytes=ssd_bytes, ssd_read_requests=ssd_requests)
    return {"warmup_requests": warmup_count, "timed_requests": len(expected[1]),
            "generated_tokens_per_run": tokens, "results": results}


def table_rows(summary):
    rows = []
    for method, name in METHODS.items():
        metrics = summary["results"][method]
        requests = metrics["ssd_read_requests"]
        count = str(requests) if requests is not None else "—"
        rows.append(f"| {name} | {metrics['ttft_p99_ms'] / 1000:.2f} | {metrics['tokens_per_s']:.2f} | "
                    f"{metrics['response_p99_ms'] / 1000:.2f} | {metrics['peak_pending_first_token']} | "
                    f"{metrics['ssd_read_bytes'] / 2**30:.2f} / {count} |")
    return "\n".join(rows)


def main():
    check_historical()
    with ZipFile(FOLDER / "paced-replays.zip") as archive:
        actual = paced_summary(archive)
    expected = json.loads((FOLDER / "paced-summary.json").read_bytes())
    if actual != expected:
        raise ValueError("paced replay metrics differ from the summary")
    rows = table_rows(actual)
    if rows not in (FOLDER / "README.md").read_text(encoding="utf-8"):
        raise ValueError("paced replay metrics differ from the result table")
    print(rows)


if __name__ == "__main__":
    main()
