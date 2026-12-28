"""Verify the published Qwen3-8B Mooncake replay table from its request archive."""

import json
from math import isclose
from pathlib import Path
import sys
from zipfile import ZipFile


FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parents[2]))

from macro.bailian_results import replay_cohort, replay_metrics
from macro.sharegpt_serving import split_warmup


def main():
    summary = json.loads((FOLDER / "summary.json").read_bytes())
    with ZipFile(FOLDER / "matched-replays.zip") as archive:
        plan = json.loads(archive.read("public-serving-plan.json"))
        plan["trace_timed_origin_ms"] = (summary["window_ms"][0]
                                         - plan["sessions"][0]["requests"][0]["source_timestamp_ms"])
        expected = [{row["id"]: (row["prompt_tokens"], row["output_tokens"], row["arrival_ms"])
                     for session in phase for row in session["requests"]}
                    for phase in split_warmup(plan, summary["warmup_requests"])]
        for method, result in summary["results"].items():
            if result is None:
                continue
            record = json.loads(archive.read(result["source"]))
            (warmup,), (timed,) = record["warmup_trials"], record["trials"]
            if [replay_cohort(warmup), replay_cohort(timed)] != expected:
                raise ValueError(f"{method}: requests differ from the published replay plan")
            if (len(timed), max(row["output_tokens"] for row in timed),
                    sum(row["output_tokens"] for row in timed)) != (
                        summary["timed_requests"], summary["timed_output_cap"], summary["generated_tokens_per_run"]):
                raise ValueError(f"{method}: timed request counts differ from the summary")
            actual = replay_metrics(timed, tail_percentile=99)
            if any(not isclose(actual[key], value, rel_tol=1e-12) for key, value in result["metrics"].items()):
                raise ValueError(f"{method}: metrics differ from the summary")
            print(method, json.dumps(result["metrics"]))


if __name__ == "__main__":
    main()
