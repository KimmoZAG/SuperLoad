"""Audit a release or reproduce it on Ascend from the measured Git commit."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from report.release_data import ResultsRelease
from superload.cli import positive, write_json

from .audit import audit_results


ROOT = Path(__file__).resolve().parents[2]
RELEASE = Path(__file__).with_name("comparison-results-release.json")
PUBLIC_WORKLOADS_RELEASE = Path(__file__).with_name("public-workloads-results-release.json")


def hardware_arguments(command):
    command.add_argument("--corpus", type=Path, required=True, help="directory for the two KV corpus layouts")
    command.add_argument("--device", type=int, default=0, help="logical Ascend device number")
    command.add_argument("--numa-node", type=int, help="CPU affinity for the pageable Buffered I/O pipeline")
    command.add_argument("--output", type=Path, required=True)


def parse_args():
    parser = argparse.ArgumentParser(prog="python3 -m micro.workloads", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="recompute metrics and audit raw records without an NPU")
    data = audit.add_mutually_exclusive_group()
    data.add_argument("--archive", type=Path, help="offline copy of the pinned Release ZIP")
    data.add_argument("--results", type=Path, help="audit a local measurement directory")
    audit.add_argument("--source", type=Path, help="source tree to match against implementation checksums")
    audit.add_argument("--output", type=Path, help="write the audit and per-trial metrics as JSON")
    replay = commands.add_parser("reproduce", help="replay the historical Release with its original source on Ascend")
    hardware_arguments(replay)
    replay.add_argument("--archive", type=Path, help="offline copy of the pinned Release ZIP")
    replay.add_argument("--storage-label", default="unspecified", help="storage backend label for the run")
    replay.add_argument("--pair-limit", type=positive, help="take a deterministic subset for a smoke test")
    replay.add_argument("--repeat", type=positive, help="override the repetition count recorded in the release")
    verify = commands.add_parser("verify-hbm", help="rerun the full-page checks for measured minimum/maximum pairs")
    hardware_arguments(verify)
    verify.add_argument("--results", type=Path, required=True, help="measurement directory containing plan and results")
    cohort = commands.add_parser("rebuild-cohort", help="regenerate and verify the published plan from the Mooncake trace")
    cohort.add_argument("--trace", type=Path, required=True, help="Mooncake FAST'25 Tool & Agent trace JSONL")
    cohort.add_argument("--archive", type=Path, help="offline copy of the pinned Release ZIP")
    cohort.add_argument("--output", type=Path, required=True, help="write the verified plan as JSON")
    public_cohorts = commands.add_parser("rebuild-public-workloads", help="verify the four public trace cohorts")
    public_cohorts.add_argument("--archive", type=Path, help="local copy of the public workloads Release ZIP")
    public_cohorts.add_argument("--output", type=Path, required=True, help="directory for all five verified plans")
    public_audit = commands.add_parser("audit-public-workloads", help="check public measurements against the execution evidence")
    public_audit.add_argument("--archive", type=Path, help="local copy of the public workloads Release ZIP")
    public_audit.add_argument("--original-records", type=Path, help="verify a local copy of the original Coder records ZIP")
    public_audit.add_argument("--output", type=Path, help="write the audit as JSON")
    return parser.parse_args()


def print_audit(report):
    verification = report["hbm_verification"]
    print(f"Audited {report['timed_windows']} timed windows and {verification['windows']} full HBM checks "
          f"({verification['pages']} pages). SuperLoad leads in {report['wins']}/{len(report['comparisons'])} metrics.")


def audit_measurements(directory, source, *, commit=None, release_tag=None):
    if source is not None:
        return audit_results(directory, source)
    if commit is None and release_tag is None:
        return audit_results(directory, ROOT)

    from .reproduce import checkout_source

    with tempfile.TemporaryDirectory(prefix="superload-source-") as temporary:
        source = Path(temporary)
        checkout_source(ROOT, commit, source, release_tag=release_tag)
        return audit_results(directory, source)


def main():
    args = parse_args()
    if args.command == "rebuild-cohort":
        from .cohort import rebuild_cohort

        release = ResultsRelease.read(RELEASE)
        with release.unpack(ROOT / "build" / "results", archive=args.archive) as reference:
            plan = rebuild_cohort(args.trace, (reference / "plan.json").read_bytes())
        write_json(plan, args.output)
        print(f"Rebuilt {len(plan['pairs'])} request pairs; plan bytes match {release.tag}.")
        return 0
    if args.command == "rebuild-public-workloads":
        from .rebuild_public_workloads import rebuild_public_workloads

        release = ResultsRelease.read(PUBLIC_WORKLOADS_RELEASE)
        with release.unpack(ROOT / "build" / "results", archive=args.archive) as reference:
            rebuild_public_workloads(reference, args.output)
        return 0
    if args.command == "audit-public-workloads":
        from .audit_public_workloads import audit_public_workloads

        release = ResultsRelease.read(PUBLIC_WORKLOADS_RELEASE)
        with release.unpack(ROOT / "build" / "results", archive=args.archive) as reference:
            report = audit_public_workloads(reference, release, ROOT, originals=args.original_records)
        if args.output is not None:
            write_json(report, args.output)
        print(f"Audited {len(report['runs'])} runs, {report['timed_windows']} timed windows, "
              f"{report['reported_edge_page_reads']} reported first/last page reads, and "
              f"{report['verified_source_files']} retained source files.")
        return 0
    if args.command == "verify-hbm":
        from .verify_hbm import verify_hbm

        write_json(verify_hbm(args.results, args.corpus, args.device, args.numa_node), args.output)
        return 0
    if args.command == "audit" and args.results is not None:
        buffered = args.results / "buffered.json"
        if buffered.is_file() and json.loads(buffered.read_bytes())["schema"] == 4:
            from .audit import audit_current

            report = audit_current(args.results)
            if args.output is not None:
                write_json(report, args.output)
            print(f"Audited {report['timed_windows']} comparison windows and their first/last-page verification counts.")
            return 0
        manifest = args.results / "run-manifest.json"
        commit = None
        if args.source is None and manifest.is_file():
            commit = json.loads(manifest.read_bytes()).get("source_commit")
        report = audit_measurements(args.results, args.source, commit=commit)
    else:
        release = ResultsRelease.read(RELEASE)
        with release.unpack(ROOT / "build" / "results", archive=args.archive) as reference:
            if args.command == "audit":
                report = audit_measurements(reference, args.source, commit=release.commit, release_tag=release.tag)
            else:
                from .reproduce import reproduce

                report = reproduce(args, ROOT, release, reference)
    if args.command == "audit" and args.output is not None:
        write_json(report, args.output)
    print_audit(report)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
