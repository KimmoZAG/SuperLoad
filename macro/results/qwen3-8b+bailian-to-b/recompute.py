"""Verify the published Qwen3-8B Bailian To-B replay tables from their request archives."""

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


def archive_summary(archive):
    plan = json.loads(archive.read("public-serving-plan.json"))
    provenance = json.loads(archive.read("provenance.json"))
    warmup_count = plan["trace_warmup_requests"]
    expected = plan_cohorts(plan, warmup_count)
    tokens = sum(output for _, output, _ in expected[1].values())
    page_bytes = provenance["page_bytes"]
    results = {}
    for method in METHODS:
        record = json.loads(archive.read(f"{method}.json"))
        warmup, timed = record["warmup"], record["timed"]
        if (replay_cohort(warmup), replay_cohort(timed)) != expected:
            raise ValueError(f"{method}: requests differ from the published replay plan")
        if max(row["output_tokens"] for row in timed) > provenance["trace_selection"]["timed_output_cap"]:
            raise ValueError(f"{method}: timed output exceeds the published cap")
        metrics = replay_metrics(timed, tail_percentile=99)
        events = [(row["arrival_ms"], 1) for row in timed]
        events.extend((row["arrival_ms"] + row["ttft_ms"], -1) for row in timed)
        if method == "lmcache":
            counters = record["l2_completed"]
            pages = counters["measured"]["pages"] - counters["warmup"]["pages"]
            loads_warmup, loads_measured = counters["warmup"].get("loads"), counters["measured"].get("loads")
            loads = None if loads_warmup is None or loads_measured is None else loads_measured - loads_warmup
            if pages < 0 or (loads is not None and loads < 0):
                raise ValueError("LMCache: L2 counters went backwards")
            ssd_bytes = pages * page_bytes
            ssd_requests = None if loads or pages else 0
        else:
            ssd_bytes = sum(row["storage_bytes"] for row in timed)
            ssd_requests = sum(row["storage_bytes"] > 0 for row in timed)
        results[method] = {key: metrics[key] for key in ("ttft_p99_ms", "tokens_per_s", "response_p99_ms")}
        results[method].update(peak_pending_first_token=max(accumulate(delta for _, delta in sorted(events))),
                               ssd_read_bytes=ssd_bytes, ssd_read_requests=ssd_requests)
    return {"warmup_requests": warmup_count, "timed_requests": len(expected[1]),
            "generated_tokens_per_run": tokens, "results": results}


def check_run(zip_name, summary_name):
    with ZipFile(FOLDER / zip_name) as archive:
        actual = archive_summary(archive)
    published = json.loads((FOLDER / summary_name).read_bytes())
    for key in ("warmup_requests", "timed_requests", "generated_tokens_per_run"):
        if published[key] != actual[key]:
            raise ValueError(f"{summary_name}: {key} differs from the archive")
    for method, metrics in actual["results"].items():
        record = published["results"][method]["metrics"]
        for key, value in metrics.items():
            if value is None or record[key] is None:
                if value is not record[key] and value != record[key]:
                    raise ValueError(f"{summary_name}/{method}: {key} differs from the archive")
            elif not isclose(record[key], value, rel_tol=1e-9):
                raise ValueError(f"{summary_name}/{method}: {key} differs from the archive")
    print(summary_name, "verified")
    return actual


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
    readme = (FOLDER / "README.md").read_text(encoding="utf-8")
    for zip_name, summary_name in (("matched-replays.zip", "summary.json"),
                                   ("paced-replays.zip", "paced-summary.json")):
        actual = check_run(zip_name, summary_name)
        rows = table_rows(actual)
        if rows not in readme:
            raise ValueError(f"{zip_name}: metrics differ from the README table")
        print(rows)


if __name__ == "__main__":
    main()

