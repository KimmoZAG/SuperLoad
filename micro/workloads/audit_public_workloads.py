"""Cross-check the public workload Release with its retained execution evidence."""

import json
import re
from hashlib import sha256 as hash_bytes
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from micro.workloads.comparison_data import read

from .audit import check_order, sha256
from .public_workloads import SOURCES
from .reproduce import checkout_source


EVIDENCE = Path(__file__).with_name("evidence") / "public-workloads-2026-11-29"
START = re.compile(r"(\S+\+00:00) (\S+) (?:(buffered-pinned|direct) preflight|process and NPU check)")
ROUND = re.compile(r"(buffered|direct): completed trial ([12])/2, (\d+) controls")
RECORDED = re.compile(r"(\S+\+00:00) (\S+) (measurement|buffered-pinned|direct) recorded")
NPU = re.compile(r"\|\s*(\d+)\s+910B2\s+\|\s+OK\s+\|")
DEVICES = {"buffered": 5, "buffered-pinned": 6, "direct": 6}


def check_files(directory, expected):
    actual = {file.relative_to(directory).as_posix(): sha256(file)
              for file in directory.rglob("*") if file.is_file()}
    if actual != expected:
        raise ValueError(f"missing, extra or changed evidence files in {directory}")


def check_original_records(path, evidence, excerpts):
    if sha256(path) != evidence["original_records"]["archive_sha256"]:
        raise ValueError("original evidence ZIP checksum mismatch")

    with ZipFile(path) as archive:
        entries = evidence["original_records"]["files"]
        if sorted(archive.namelist()) != sorted(entries):
            raise ValueError("unexpected original evidence ZIP entries")
        originals = {name: archive.read(name) for name in entries}
        for name, original in originals.items():
            if hash_bytes(original).hexdigest() != entries[name]:
                raise ValueError(f"original record checksum mismatch for {name}")
        for filename, spec in evidence["excerpts"].items():
            lines = iter(originals[spec["original"]].splitlines())
            for line in (excerpts / filename).read_bytes().splitlines():
                if not any(original == line for original in lines):
                    raise ValueError(f"excerpt line is missing from the original {spec['original']}")


def check_source(root, source):
    with TemporaryDirectory(prefix="superload-public-source-") as temporary:
        base = Path(temporary) / "base"
        override = Path(temporary) / "override"
        for key, output in (("base", base), ("override", override)):
            revision = source[key]
            checkout_source(root, revision["commit"], output, release_tag=revision["tag"])
        path = source["override"]["file"]
        if path not in source["files"]:
            raise ValueError("source overlay is absent from the retained package")
        (base / path).write_bytes((override / path).read_bytes())
        expected = {name.removeprefix("superload/"): digest for name, digest in source["files"].items()}
        check_files(base / "superload", expected)


def read_completions(logs):
    completed = {}
    unfinished = []
    for path in logs:
        active = None
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if match := START.fullmatch(line):
                if active is not None:
                    unfinished.append(active)
                start, slug, mode = match.groups()
                current = slug, mode or "buffered"
                active = {"workload": slug, "profile": current[1], "log": path.name,
                          "started_utc": start, "devices": [], "rounds": []}
            elif active is None:
                continue
            elif match := NPU.match(line):
                active["devices"].append(int(match[1]))
            elif match := ROUND.fullmatch(line):
                mode, trial, size = match.groups()
                expected = "direct" if active["profile"] == "direct" else "buffered"
                if mode != expected:
                    raise ValueError(f"round modes disagree in {path.name} for {current}")
                active["rounds"].append((int(trial), int(size)))
            elif match := RECORDED.fullmatch(line):
                end, slug, mode = match.groups()
                if (slug, "buffered" if mode == "measurement" else mode) != current or current in completed:
                    raise ValueError(f"unexpected completion for {current} in {path.name}")
                active["finished_utc"] = end
                completed[current] = active
                active = None
        if active is not None:
            unfinished.append(active)
    return completed, unfinished


def audit_public_workloads(directory, release, root, *, originals=None):
    evidence = json.loads((EVIDENCE / "manifest.json").read_bytes())
    published = evidence["measurements"]
    if evidence["schema"] != 1 or (release.tag, release.sha256) != (published["tag"], published["sha256"]):
        raise ValueError("execution evidence points to a different published result")
    check_files(directory, published["files"])
    excerpts = EVIDENCE / "excerpts"
    check_files(excerpts, {name: spec["sha256"] for name, spec in evidence["excerpts"].items()})
    if originals is not None:
        check_original_records(originals, evidence, excerpts)
    check_source(root, evidence["source"])
    logs, unfinished = read_completions(sorted(excerpts.glob("*.log")))
    if set(logs) != {(slug, profile) for slug in SOURCES for profile in DEVICES}:
        raise ValueError("the execution logs do not cover the four workloads and three profiles")

    runs = []
    for slug in SOURCES:
        plan, profiles = read(directory / slug, workload="public-prefix-comparison")
        if plan["source"] != slug:
            raise ValueError(f"unexpected plan source for {slug}")
        for profile, run in profiles.items():
            check_order(run, f"{slug}/{profile}", len(plan["pairs"]))
            if run["pairs"] != list(range(len(plan["pairs"]))) or run["run_seed"] != 20261128:
                raise ValueError(f"unexpected measured cohort or seed for {slug}/{profile}")
            observed = logs[slug, profile]
            trials = run["trials"]
            rounds = [(index, len(trial)) for index, trial in enumerate(trials, start=1)]
            if observed["rounds"] != rounds or observed["devices"] != [DEVICES[profile]]:
                raise ValueError(f"execution log disagrees with results for {slug}/{profile}")
            runs.append({**observed, "pairs": len(run["pairs"]), "timed_windows": sum(map(len, trials)),
                         "reported_edge_page_reads": sum(row["verified_blocks"] for trial in trials for row in trial)})

    return {"release": release.tag, "verified_source_files": len(evidence["source"]["files"]),
            "original_records_checked": originals is not None, "runs": runs, "unfinished_preflights": unfinished,
            "timed_windows": sum(run["timed_windows"] for run in runs),
            "reported_edge_page_reads": sum(run["reported_edge_page_reads"] for run in runs)}
