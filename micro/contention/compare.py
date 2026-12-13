"""Replay the four contention cases and check HBM for every active loader."""

import argparse
import hashlib
import json
import shutil
import tempfile
from itertools import product
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from micro.workloads.audit import extreme_pairs
from micro.workloads.comparison_data import PROFILES, methods_for, p95, verify_bytes
from superload.benchmark import COMPARISON_METHODS
from superload.benchmark.comparison import LAYOUTS, measure
from superload.benchmark.prefix import CASES, CORPUS_SEED, STAGGER_MS
from superload.cli import write_json
from superload.dataset.corpus import generate
from superload.dataset.prefix import GEOMETRY
from superload.hardware.preflight import require_idle


def read_json(path):
    return json.loads(path.read_bytes())


def measure_replay(config, plan, payload, selected, preflight, *, full_readback, pages=None):
    hardware = config.device != "cpu"
    if hardware:
        preflight.mkdir(parents=True, exist_ok=True)
    if not (config.corpus / "manifest.json").exists():
        if hardware:
            require_idle(preflight)
        count = len(plan["file_page_hashes"])
        materialized = count if pages is None else len(pages)
        config.corpus.mkdir(parents=True, exist_ok=True)
        required = len(LAYOUTS) * materialized * GEOMETRY.page_bytes
        available = shutil.disk_usage(config.corpus).free
        if available < required:
            raise OSError(f"Corpus needs {required / (1 << 30):.2f} GiB, only {available / (1 << 30):.2f} GiB available")
        print(f"Preparing {materialized}/{count} deterministic KV pages in each layout", flush=True)
        generate(config.corpus, GEOMETRY, CORPUS_SEED, page_count=count, layouts=LAYOUTS, pages=pages)
    if hardware:
        require_idle(preflight)
    print(f"Starting {config.io}/{config.host_buffer}: {len(selected)} pairs × {config.repeat} rounds", flush=True)
    return measure(config, plan, payload, contention=not full_readback, selected=selected, full_readback=full_readback)


def replay_batches(args, config, plan, payload, selected, preflight):
    if args.full_readback or args.batch_pairs < 1:
        raise ValueError("pair batches apply to contention measurements and must be positive")
    groups = [selected[i:i + args.batch_pairs] for i in range(0, len(selected), args.batch_pairs)]
    checkpoints = args.work / (args.profile + "-batches")
    checkpoints.mkdir(exist_ok=True)
    args.corpus.mkdir(parents=True, exist_ok=True)
    merged = None
    for index, group in enumerate(groups):
        name = f"batch-{index + 1:02d}"
        checkpoint = checkpoints / (name + ".json")
        if checkpoint.is_file():
            current = read_json(checkpoint)
            if current.get("method_configs", {}).get("strata-io", {}).get("policy") != "strata":
                raise ValueError(f"{name} uses the old Strata I/O baseline; choose a new output directory")
            if (current["schema"], current["pairs"], current["plan_sha256"], current["io"], current["run_seed"],
                    current["chunk_blocks"], len(current["trials"]), methods_for(current)) != (
                4, group, hashlib.sha256(payload).hexdigest(), config.io, config.seed,
                config.chunk_blocks, config.repeat, COMPARISON_METHODS,
            ):
                raise ValueError(f"{name} checkpoint does not match the requested measurements")
        else:
            pages = {page for i in group for role in ("small", "large") for page in plan["pairs"][i][role]}
            print(f"{args.profile} {name}/{len(groups):02d}: {len(group)} pairs, {len(pages)} KV pages", flush=True)
            with tempfile.TemporaryDirectory(prefix=name + "-", dir=args.corpus) as directory:
                batch_config = SimpleNamespace(**vars(config))
                batch_config.corpus = Path(directory)
                current = measure_replay(batch_config, plan, payload, group, preflight / name,
                                         full_readback=False, pages=pages)
                write_json(current, checkpoint)
        if merged is None:
            merged = current
        else:
            if merged.get("method_configs") != current.get("method_configs"):
                raise ValueError(f"{name} has different method configurations")
            for combined, trial in zip(merged["trials"], current["trials"]):
                combined.extend(trial)
    return {**merged, "pairs": selected, "layout_batches": groups}


def replay(args):
    reference = args.reference
    payload = (reference / "plan.json").read_bytes()
    plan = json.loads(payload)
    original = read_json(reference / (args.profile + ".json"))
    if original["plan_sha256"] != hashlib.sha256(payload).hexdigest():
        raise ValueError("the reference launch does not match its plan")
    selected = original["pairs"]
    if args.full_readback:
        selected = extreme_pairs(plan, selected)
    elif original["profile"] != "tool-agent-prefix":
        raise ValueError("contention replay requires the published contention plan")
    io, host = PROFILES[args.profile]
    config = SimpleNamespace(
        host_buffer=host, io=io, device=str(args.device), corpus=args.corpus, pair_limit=None,
        seed=original["run_seed"], repeat=1 if args.full_readback else len(original["trials"]),
        chunk_blocks=original.get("chunk_blocks", 2), numa_node=args.numa_node if args.profile == "buffered" else None,
        storage_label=args.storage_label,
    )
    args.work.mkdir(parents=True, exist_ok=True)
    result = args.work / (args.profile + ".json")
    if result.exists():
        raise FileExistsError(result)
    plan_path = args.work / "plan.json"
    if plan_path.exists() and plan_path.read_bytes() != payload:
        raise ValueError("choose a new output directory for a different replay plan")
    plan_path.write_bytes(payload)
    preflight = args.work / "preflight" / args.profile
    if args.batch_pairs is None:
        report = measure_replay(config, plan, payload, selected, preflight, full_readback=args.full_readback)
    else:
        report = replay_batches(args, config, plan, payload, selected, preflight)
    write_json(report, result)


def audit(work, full_readback=False, *, include_methods=None):
    payload = (work / "plan.json").read_bytes()
    plan = json.loads(payload)
    page_size = plan["page_bytes"]
    summary = {"profiles": {}, "full_readback": full_readback,
               "plan_sha256": hashlib.sha256(payload).hexdigest()}
    scenarios = {str(gap): (gap, ("large", "small")) for gap in (0, STAGGER_MS)} if full_readback else {
        case: (STAGGER_MS if case == "large-first-25ms" else 0, roles) for case, roles in CASES.items()
    }
    profiles = PROFILES if full_readback else ("buffered", "direct")
    reference_methods = None
    for profile in profiles:
        run = read_json(work / (profile + ".json"))
        io, host = PROFILES[profile]
        if (run["plan_sha256"], run["host_buffers"], run["io"]) != (summary["plan_sha256"], [host], io):
            raise ValueError(f"{profile}: incompatible plan or I/O configuration")
        if "layout_batches" in run and [i for group in run["layout_batches"] for i in group] != run["pairs"]:
            raise ValueError(f"{profile}: layout batches do not cover the expected pairs")
        method_ids = methods_for(run)
        signature = (method_ids, run.get("method_configs"))
        if reference_methods is not None and signature != reference_methods:
            raise ValueError("contention profiles must use the same method versions")
        reference_methods = signature
        expected = set(product(run["pairs"], scenarios, method_ids))
        selected_methods = tuple(method for method in method_ids
                                 if include_methods is None or method in include_methods)
        rounds = []
        verified_count = 0
        for trial in run["trials"]:
            rows = {}
            for row in trial:
                case = str(row["gap_ms"]) if full_readback else row["case"]
                gap, roles = scenarios[case]
                pair = plan["pairs"][row["pair"]]
                key = (row["pair"], case, row["method"])
                if key in rows or row["gap_ms"] != gap or set(row["requests"]) != set(roles):
                    raise ValueError(f"{profile}: incorrect or repeated window {key}")
                counts = [len(pair[role]) for role in roles]
                checked = sum(counts if full_readback else (min(2, count) for count in counts))
                if row["verified_blocks"] != checked:
                    raise ValueError(f"{profile}: incomplete HBM validation for {key}")
                for role, count in zip(roles, counts):
                    timings = row["requests"][role]
                    verify_bytes(timings, count, page_size, row["method"], run)
                if row["method"] in selected_methods:
                    verified_count += checked
                rows[key] = row
            if rows.keys() != expected:
                raise ValueError(f"{profile}: incomplete comparison")
            rounds.append(rows)
        if not rounds:
            raise ValueError(f"{profile}: missing rounds")
        methods = {
            method: {
                case: {
                    role: median(p95([round_[(i, case, method)]["requests"][role]["ready_ms"]
                                      for i in run["pairs"]]) for round_ in rounds)
                    for role in roles
                }
                for case, (_, roles) in scenarios.items()
            }
            for method in selected_methods
        }
        summary["profiles"][profile] = {
            "pairs": run["pairs"], "rounds": len(rounds), "windows": len(rounds) * len(run["pairs"]) * len(scenarios) * len(selected_methods),
            "verified_hbm_pages": verified_count, "backend": run["backend"], "ready_p95_ms": methods,
        }
        if "layout_batches" in run:
            summary["profiles"][profile]["layout_batches"] = run["layout_batches"]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("replay")
    run.add_argument("--reference", type=Path, required=True)
    run.add_argument("--work", type=Path, required=True)
    run.add_argument("--corpus", type=Path, required=True)
    run.add_argument("--profile", choices=PROFILES, required=True)
    run.add_argument("--device", default="0")
    run.add_argument("--numa-node", type=int)
    run.add_argument("--storage-label", default="unspecified")
    run.add_argument("--batch-pairs", type=int, help="materialize only the needed KV pages for each batch of pairs")
    offline = commands.add_parser("audit")
    offline.add_argument("--work", type=Path, required=True)
    offline.add_argument("--published-methods", action="store_true",
                         help="summarize the five current methods from the validated records")
    for command in (run, offline):
        command.add_argument("--full-readback", action="store_true",
                             help="verify every HBM page for the published smallest and largest formal pairs")
    args = parser.parse_args()
    if args.command == "replay":
        replay(args)
    else:
        report = audit(args.work, args.full_readback,
                       include_methods=COMPARISON_METHODS if args.published_methods else None)
        write_json(report, args.work / "summary.json")
        for profile, result in report["profiles"].items():
            print(f"{profile}: {result['windows']} windows, {result['verified_hbm_pages']} verified HBM pages")


if __name__ == "__main__":
    main()
