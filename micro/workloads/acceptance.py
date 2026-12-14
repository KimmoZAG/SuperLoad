"""Audit packaged measurements or run the two acceptance campaigns on Ascend."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from zipfile import ZipFile

from micro.workloads.comparison_data import PROFILES, compare_with_controls, read, summarize
from report.release_data import ResultsRelease
from superload.benchmark import COMPARISON_METHODS
from superload.cli import write_json
from superload.hardware.preflight import require_idle

from .public_workloads import SOURCES
from .reproduce import capture_environment, run_logged
from macro.sharegpt_serving import PUBLISHED_RESULTS, SERVING_METHODS, audit as audit_serving, audit_archive


ROOT = Path(__file__).resolve().parents[2]
SERVING_ARCHIVE = PUBLISHED_RESULTS / "measurements.zip"
FORMAL = "tool-agent-comparison"
PUBLIC = "public-prefix-comparison"


@contextmanager
def public_records(records, cache):
    manifests = Path(__file__).resolve().parent
    with ExitStack() as stack:
        formal = ResultsRelease.read(manifests / "comparison-results-release.json")
        public = ResultsRelease.read(manifests / "public-workloads-results-release.json")
        formal_dir = stack.enter_context(formal.unpack(cache, archive=records / formal.asset if records else None))
        public_dir = stack.enter_context(public.unpack(cache, archive=records / public.asset if records else None))
        yield [("mooncake-tool-agent", FORMAL, formal_dir),
               *((name, PUBLIC, public_dir / name) for name in SOURCES)]


def comparison(metric, candidate, best_method, best):
    direction = 1 if metric in ("gib_s", "output_tokens_per_s", "requests_per_s") else -1
    return {"metric": metric, "control": best_method, "control_value": best, "superload": candidate,
            "improvement_pct": direction * 100 * (candidate - best) / best}


def summarize_workload(name, plan, runs):
    expected_pairs = list(range(len(plan["pairs"])))
    if any(run["pairs"] != expected_pairs or len(run["trials"]) != 2 for run in runs.values()):
        raise ValueError(f"expected all published pairs and two rounds for {name}")
    scores = compare_with_controls(summarize(plan, runs, include_methods=COMPARISON_METHODS))
    return {
        "workload": name, "pairs": len(expected_pairs),
        "timed_windows": sum(row["method"] in COMPARISON_METHODS
                             for run in runs.values() for trial in run["trials"] for row in trial),
        "corpus_bytes": 2 * len(plan["file_page_hashes"]) * plan["page_bytes"],
        "comparisons": [
            {"profile": score["profile"], "gap_ms": score["gap_ms"],
             **comparison(score["metric"], score["superload"], score["control"], score["control_value"])}
            for score in scores
        ],
    }


def serving_summary(report):
    metrics = report["metrics"]
    if set(metrics) != set(SERVING_METHODS):
        raise ValueError("serving acceptance requires all six methods")
    results = []
    measures = (
        ("low_ttft_p95_ms", min, lambda row: row["short"]["ttft_p95_ms"]),
        ("larger_ttft_p95_ms", min, lambda row: row["larger"]["ttft_p95_ms"]),
        ("overall_ttft_p95_ms", min, lambda row: row["ttft_p95_ms"]),
        ("output_tokens_per_s", max, lambda row: row["tokens_per_s"]),
        ("requests_per_s", max, lambda row: row["requests_per_s"]),
    )
    for metric, best, value in measures:
        label = best((m for m in metrics if m != "superload"), key=lambda m: value(metrics[m]))
        results.append(comparison(metric, value(metrics["superload"]), label, value(metrics[label])))
    return {"output_limit": report["output_limit"], "methods": metrics, "comparisons": results,
            "verified_requests": sum(row["requests"] for row in metrics.values())}


def audit(records):
    with public_records(records, ROOT / "build" / "results") as workloads:
        public = [summarize_workload(name, *read(path, workload=kind)) for name, kind, path in workloads]
    result = serving_summary(audit_archive(SERVING_ARCHIVE))
    return {"public": {"methods": COMPARISON_METHODS, "workloads": public}, "serving": result}


def empty_work(work):
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError(f"choose an empty work directory: {work}")
    return work


def replay_public(args):
    work = empty_work(args.work)
    capture_environment(work)
    results = []
    with public_records(args.records, ROOT / "build" / "results") as workloads:
        for name, kind, source in workloads:
            plan, published = read(source, workload=kind)
            summarize_workload(name, plan, published)
            destination = work / name
            destination.mkdir()
            plan_path = destination / "plan.json"
            shutil.copyfile(source / "plan.json", plan_path)
            for profile, (io, host) in PROFILES.items():
                run = published[profile]
                arguments = ["prefix-compare", "--plan", plan_path, "--corpus", work / "corpus" / name,
                             "--io", io, "--host-buffer", host, "--device", args.device,
                             "--repeat", len(run["trials"]), "--seed", run["run_seed"],
                             "--chunk-blocks", run["chunk_blocks"], "--storage-label", args.storage_label,
                             "--output", destination / f"{profile}.json"]
                if profile == "buffered" and args.numa_node is not None:
                    arguments.extend(("--numa-node", args.numa_node))
                preflight = destination / "preflight" / profile
                preflight.mkdir(parents=True)
                require_idle(preflight)
                run_logged("superload", arguments, ROOT, ROOT, destination / f"{profile}.log")
            results.append(summarize_workload(name, *read(destination, workload=kind)))
    write_json({"methods": COMPARISON_METHODS, "workloads": results}, work / "comparison.json")


def replay_serving(args):
    work = empty_work(args.work)
    model = args.model.resolve(strict=True)
    dataset = args.dataset.resolve(strict=True)
    with ZipFile(SERVING_ARCHIVE) as source:
        plan = json.loads(source.read("public-serving-plan.json"))
        settings = json.loads(source.read("summary.json"))
        engine = json.loads(source.read("superload.json"))["engine_config"]
    common = ("--work", work)
    run_logged("macro.sharegpt_serving", ("plan", *common, "--model", model, "--dataset", dataset,
               "--sessions", settings["sessions"], "--max-output", settings["output_limit"],
               "--max-context", settings["context"], "--session-rate", settings["session_rate"],
               "--think-ms", settings["think_ms"], "--random-seed", plan["seed"]), ROOT, ROOT, work / "plan.log")
    rebuilt_plan = json.loads((work / "public-serving-plan.json").read_bytes())
    for receipt in (plan, rebuilt_plan):
        receipt["model"] = Path(receipt["model"]).name
    if rebuilt_plan != plan:
        raise ValueError("reconstructed serving plan differs from the published plan")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_BATCH_INVARIANT", "0")
    for phase in ("seed", "superload", "bidaw", "chunk-rr", "fifo", "libra", "strata-io"):
        preflight = work / "preflight" / phase
        preflight.mkdir(parents=True)
        flags = () if phase == "seed" else (
            "--max-num-seqs", engine["max_num_seqs"], "--decode-graph",
            "--cache-pages", settings["cache_pages"], "--repeat", settings["repeats"],
        )
        require_idle(preflight)
        run_logged("macro.sharegpt_serving", (phase, *common, *flags), ROOT, ROOT, work / f"{phase}.log")
    report = audit_serving(work)
    write_json(report, work / "summary.json")
    write_json(serving_summary(report), work / "acceptance.json")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    offline = commands.add_parser("audit", help="recompute the five public loads and six vLLM methods offline")
    offline.add_argument("--output", type=Path, default=Path("runs/acceptance.json"))
    public = commands.add_parser("replay-public", help="replay all five published workload plans on Ascend")
    public.add_argument("--work", type=Path, required=True)
    public.add_argument("--device", type=int, default=0)
    public.add_argument("--numa-node", type=int)
    public.add_argument("--storage-label", default="unspecified")
    for command in (offline, public):
        command.add_argument("--records", type=Path, help="directory containing the pinned Release ZIPs")
    serving = commands.add_parser("replay-serving", help="run the matched six-method vLLM-Ascend replay")
    serving.add_argument("--work", type=Path, required=True)
    serving.add_argument("--model", type=Path, required=True)
    serving.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    if args.command != "audit" and sys.platform != "linux":
        parser.error("hardware replays require Linux and Ascend")
    return args


def main():
    args = parse_args()
    if args.command == "audit":
        report = audit(args.records)
        write_json(report, args.output)
        count = sum(row["timed_windows"] for row in report["public"]["workloads"])
        print(f"Verified {count} paired windows and {report['serving']['verified_requests']} serving requests.")
    elif args.command == "replay-public":
        replay_public(args)
    else:
        replay_serving(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
