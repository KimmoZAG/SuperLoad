"""Replay the connector mechanisms against one seeded model KV file on Ascend."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from superload.hardware.preflight import require_idle
from macro.vllm_ascend import CONNECTOR_COMPARISON, public_plan
from macro.vllm_data import load_event, read, read_events, summarize_report
from superload.cli import write_json


def comparison_methods(include_fifo, include_rr):
    if include_rr:
        return tuple(CONNECTOR_COMPARISON)
    return tuple(m for m in CONNECTOR_COMPARISON if m != "chunk-rr" and (include_fifo or m != "fifo"))


def audit(work, *, include_fifo=False, include_rr=False, record_output_mismatches=False):
    methods = comparison_methods(include_fifo, include_rr)
    labels = {method: [method, method + "-reverse"] for method in methods}
    plan, runs = read(work, labels, record_output_mismatches=record_output_mismatches)
    seed = json.loads((work / "seed.json").read_bytes())
    output_counts = {r["output_tokens"] for r in seed["requests"]}
    if len(output_counts) != 1:
        raise ValueError("inconsistent generation lengths in seed")
    verified_bytes = 0
    for method, names in labels.items():
        _, chunk, capacity, slots = CONNECTOR_COMPARISON[method]
        for name in names:
            result = json.loads((work / (name + ".json")).read_bytes())
            config = result["reload_config"]
            if (config["chunk_pages"], config["buffer_pages"], config["buffer_count"]) != (chunk, capacity, slots):
                raise ValueError(f"incorrect staging or chunk configuration for {name}")
            if len(result["trials"]) != 3 or any(len(trial) != 8 for trial in result["trials"]):
                raise ValueError(f"expected three complete rounds for {name}")
            if result["batch_invariant"] != seed["batch_invariant"]:
                raise ValueError(f"different engine numerical mode for {name}")
            events = read_events(work / (name + "-loads.jsonl"))
            for i, job in enumerate(plan["requests"]):
                event = load_event(events, f"{name}--1-{i}")
                count = job["blocks"] * plan["page_bytes"]
                if event.get("verified_device_bytes") != count:
                    raise ValueError(f"incomplete warmup device readback for {name}, request {i}")
                verified_bytes += count
    report = summarize_report(plan, runs)
    report.update(batch_invariant=seed["batch_invariant"], warmup_device_bytes_verified=verified_bytes,
                  output_tokens_per_request=output_counts.pop())
    if record_output_mismatches:
        sequences_match = True
        for method, trials in runs.items():
            pairs = [(row, expected) for trial in trials for row, expected in zip(trial, seed["requests"])]
            mismatches = [row["request_id"] for row, expected in pairs
                          if row["output_sha256"] != expected["output_sha256"]]
            first_matches = sum(row["first_token_id"] == expected["first_token_id"]
                                for row, expected in pairs)
            report["metrics"][method].update(first_token_matches=first_matches,
                                             full_sequence_matches=len(pairs) - len(mismatches))
            sequences_match &= not mismatches
            report.setdefault("full_sequence_mismatches", {})[method] = mismatches
        report["output_fingerprints_match_seed"] = sequences_match
    metrics = report["metrics"]
    best = min((m for m in methods if m != "superload"), key=lambda m: metrics[m]["low_ttft_p95_ms"])
    report["best_baseline_for_smaller_reloads"] = best
    report["small_p95_reduction_pct"] = 100 * (1 - metrics["superload"]["low_ttft_p95_ms"]
                                               / metrics[best]["low_ttft_p95_ms"])
    return report


def write_report(work, args):
    report = audit(work, include_fifo=args.include_fifo, include_rr=args.include_rr,
                   record_output_mismatches=args.record_output_mismatches)
    write_json(report, work / "comparison.json")
    print(json.dumps(report["metrics"], indent=2), flush=True)


def campaign(args):
    work = args.work.resolve()
    guards = work / "preflight"
    guards.mkdir(parents=True, exist_ok=True)
    methods = comparison_methods(False, args.include_rr)
    phases = [("seed", "seed"), *((m, m) for m in methods),
              *((m, m + "-reverse") for m in reversed(methods))]
    if args.include_fifo and not args.include_rr:
        phases.extend([("fifo", "fifo"), ("fifo", "fifo-reverse")])
    for phase, label in phases:
        result = work / (label + ".json")
        if result.exists():
            if not args.resume:
                raise FileExistsError(result)
            if phase == "seed":
                seeded_plan = json.loads((work / "plan.json").read_bytes())
                seed = json.loads(result.read_bytes())
                if (seeded_plan["model"] != args.model
                        or public_plan(seeded_plan) != json.loads(args.receipt.read_bytes())
                        or seed.get("batch_invariant", "0") != os.environ.get("VLLM_BATCH_INVARIANT", "0")
                        or any(row["output_tokens"] != args.output_tokens for row in seed["requests"])):
                    raise ValueError("resume requires the same model, receipt, generation length and numerical mode")
            else:
                read(work, {phase: [label]}, record_output_mismatches=args.record_output_mismatches)
            continue
        check = guards / label
        check.mkdir(exist_ok=True)
        command = [sys.executable, "-u", "-m", "macro.vllm_ascend", phase, "--work", str(work),
                   "--model", args.model, "--io", "direct", "--label", label,
                   "--output-tokens", str(args.output_tokens)]
        if phase == "seed":
            command.extend(["--dataset", str(args.dataset), "--published-plan", str(args.receipt)])
        else:
            command.extend(["--connector-comparison", "--verify-warmup"])
        print(f"Checking device before {label}", flush=True)
        require_idle(check)
        with (work / (label + ".log")).open("a") as out:
            subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=True)
        print(f"Completed {label}", flush=True)
        if phase != "seed":
            read(work, {phase: [label]}, record_output_mismatches=args.record_output_mismatches)
    plan = json.loads((work / "plan.json").read_bytes())
    write_json(public_plan(plan), work / "public-plan.json")
    write_report(work, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model", default="/models/Qwen2.5-3B-Instruct")
    parser.add_argument("--dataset", type=Path,
                        default="/models/datasets/ShareGPT/ShareGPT_V3_unfiltered_cleaned_split.json")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--resume", action="store_true")
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument("--include-rr", action="store_true",
                         help="use all six methods in forward and reverse order (default)")
    methods.add_argument("--include-fifo", action="store_true", help="use the historical five-method protocol")
    methods.add_argument("--legacy-four-methods", action="store_true", help="use the historical four-method protocol")
    parser.add_argument("--record-output-mismatches", action="store_true",
                        help="retain complete runs and report their token mismatches separately")
    parser.add_argument("--output-tokens", type=int, choices=(1, 16), default=16)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.include_rr = not (args.include_fifo or args.legacy_four_methods)
    if args.audit_only:
        write_report(args.work, args)
    elif args.receipt:
        campaign(args)
    else:
        parser.error("--receipt is required to rebuild the published plan")
