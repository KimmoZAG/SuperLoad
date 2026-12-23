"""Verify the published four-system Exgentic v2 replay and recompute its metrics."""

import argparse
import hashlib
import json
import re
from math import isclose
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from macro.bailian_results import replay_cohort, replay_metrics
from macro.connector_results import audit_connector
from macro.sharegpt_serving import split_warmup


PUBLISHED_RESULTS = Path(__file__).parent / "results" / "glm-4.7-flash+exgentic-v2"
METHODS = ("superload", "bidaw", "strata-io", "vllm-ascend+lmcache")


def recompute(archive, summary):
    plan_bytes = archive.read("public-serving-plan.json")
    if hashlib.sha256(plan_bytes).hexdigest() != summary["public_plan_sha256"]:
        raise ValueError("public replay plan hash differs")
    plan = json.loads(plan_bytes)
    if (len(plan["sessions"]), plan["trace_warmup_requests"]) != (summary["sessions"], summary["warmup_requests"]):
        raise ValueError("public replay plan has a different session count or warmup split")
    cohorts = [
        {job["id"]: (job["prompt_tokens"], job["output_tokens"], job["arrival_ms"])
         for session in sessions for job in session["requests"]}
        for sessions in split_warmup(plan, summary["warmup_requests"])
    ]
    if set(summary["runs"]) != set(METHODS) or not all(summary["runs"].values()):
        raise ValueError("expected recorded runs for all four systems")
    reference = json.loads(archive.read(summary["runs"]["superload"][0]["source"]))

    runs = {}
    aggregates = {}
    for method in METHODS:
        runs[method] = []
        for run in summary["runs"][method]:
            source = run["source"]
            data = json.loads(archive.read(source))
            (warmup,), (timed,) = data["warmup_trials"], data["trials"]
            if (data["phase"] != method
                    or not data["reset_hbm_prefix_before_measurement"]
                    or data["engine_config"] != summary["engine_config"]):
                raise ValueError(f"{source}: different system or engine settings")
            if (replay_cohort(warmup), replay_cohort(timed)) != tuple(cohorts):
                raise ValueError(f"{source}: requests differ from the public trace")
            if (len(timed), sum(row["output_tokens"] for row in timed)) != (
                summary["requests_per_replay"], summary["output_tokens"]
            ):
                raise ValueError(f"{source}: different request or output token count")
            device = archive.read(run["device_source"]).decode()
            if run["device_bus"] not in device:
                raise ValueError(f"{source}: different device")
            if method == "vllm-ascend+lmcache":
                log = archive.read(run["server_log"]).decode()
                readers = {int(v) for v in re.findall(r"\bnum_read_workers=(\d+)\b", log)}
                if readers != {summary["ssd_read_workers"]}:
                    raise ValueError(f"{source}: different LMCache reader count")
                audit_connector(data, plan, reference)
            elif data["reload_config"]["read_workers"] != summary["ssd_read_workers"]:
                raise ValueError(f"{source}: different SSD reader count")
            if method == "superload" and (not data["reload_config"].get("early_completion")
                                           or "decode_graph_prefill_hold_ms" in data["reload_config"]):
                raise ValueError(f"{source}: expected standard asynchronous NZ scheduling with early completion")
            runs[method].append(replay_metrics(timed))
        aggregates[method] = {
            "rounds": len(runs[method]),
            **{key: mean(round_metrics[key] for round_metrics in runs[method]) for key in runs[method][0]},
        }
    return aggregates, runs


def audit_metrics(actual, recorded, label):
    if actual.keys() != recorded.keys() or any(
        not isclose(value, recorded[key], rel_tol=1e-12) for key, value in actual.items()
    ):
        raise ValueError(f"{label}: metrics differ from the recorded summary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PUBLISHED_RESULTS / "matched-replays.zip")
    args = parser.parse_args()
    summary = json.loads((PUBLISHED_RESULTS / "summary.json").read_bytes())
    with ZipFile(args.archive) as archive:
        aggregates, runs = recompute(archive, summary)
    for method in METHODS:
        audit_metrics(aggregates[method], summary["metrics"][method], method)
        for run, metrics in zip(summary["runs"][method], runs[method], strict=True):
            audit_metrics(metrics, run["metrics"], run["source"])
        print(method, json.dumps(aggregates[method]))


if __name__ == "__main__":
    main()
