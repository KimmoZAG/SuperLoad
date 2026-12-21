"""Audit the ShareGPT TP2 archive and optionally match an original wheel to a source tree."""

import argparse
import hashlib
import json
import re
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

from macro.qwen35_results import require
from macro.qwen35_sharegpt_results import RESULTS, SYSTEMS, summarize


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def wheel_files(wheel, identity):
    """Read package payloads without executing anything from the wheel."""
    require(digest(wheel.read_bytes()) == identity["plugin_wheel_sha256"], "different wheel")
    with ZipFile(wheel) as z:
        names = z.namelist()
        require(len(set(names)) == len(names), "duplicate wheel member")
        metadata, = [p for p in names if p.endswith(".dist-info/METADATA")]
        package = BytesParser().parsebytes(z.read(metadata))
        require(package["Name"] == "superload-kv" and package["Version"] == identity["plugin_version"],
                "package identity mismatch")
        modules = {p: digest(z.read(p)) for p in names if p.startswith("superload/") and
                   (p.endswith(".py") or p.startswith("superload/manifests/") and p.endswith(".json"))}
    require("superload/integrations/hybrid_vllm.py" in modules, "missing TP2 implementation")
    return modules


def source_files(source):
    package = source / "superload"
    files = [*package.rglob("*.py"), *(package / "manifests").glob("*.json")]
    return {p.relative_to(source).as_posix(): digest(p.read_bytes()) for p in sorted(files)}


def verify_build(directory, source=None, wheel=None):
    """The public source snapshot and the original distribution are separate checks."""
    lock = load(directory / "source.json")
    identity = load(directory / "identity.json")["systems"]["SuperLoad"]
    require(lock["commit"] == identity["plugin_commit"], "unrelated source revision")
    require(lock["version"] == identity["plugin_version"], "plugin version mismatch")
    if source:
        require(digest((source / "pyproject.toml").read_bytes()) == lock["pyproject_sha256"],
                "build configuration mismatch")
        require(source_files(source) == lock["package_sha256"], "different package module set or bytes")
    if wheel:
        require(wheel_files(wheel, identity) == lock["package_sha256"], "wheel payload differs from source")
    return dict(commit=lock["commit"], checked_source=bool(source), checked_original_wheel=bool(wheel))


def compare_outputs(left, right):
    result = []
    for a, b in zip(left, right, strict=True):
        require(a["round"] == b["round"] and a["warmup"] == b["warmup"], "unmatched rounds")
        for x, y in zip(a["requests"], b["requests"], strict=True):
            require(all(x[k] == y[k] for k in ("record", "sha256", "blocks", "prompt_tokens", "output_count")),
                    "unmatched prompts")
            for j in (x, y):
                require(all(re.fullmatch(r"[0-9a-f]{64}", j[k])
                            for k in ("sha256", "first_sha256", "output_sha256")), "invalid digest")
            first = x["first_sha256"] == y["first_sha256"]
            full = x["output_sha256"] == y["output_sha256"]
            require(first or not full, "inconsistent first token")
            result.append(dict(record=x["record"], prefix=x["blocks"] * 2048, warmup=a["warmup"],
                               round=a["round"], first=first, full=full))
    return result


def agreement(pairs):
    return dict(n=len(pairs), first=sum(p["first"] for p in pairs), full=sum(p["full"] for p in pairs),
                different=[p["record"] for p in pairs if not p["full"]])


def audit(directory):
    performance = summarize(directory)
    require(performance == load(directory / "summary.json"), "summary differs from raw archive")
    with ZipFile(directory / "matched-replays.zip") as z:
        require(sorted(z.namelist()) == sorted(SYSTEMS.values()), "unexpected archive members")
        runs = [json.loads(z.read(SYSTEMS[k]))["rounds"] for k in ("SuperLoad", "LMCache")]
    pairs = compare_outputs(*runs)
    timed = [p for p in pairs if not p["warmup"]]
    sl, lm = performance["SuperLoad"], performance["LMCache"]
    metrics = ["output_tps", "ttft_p95_ms", "latency_p95_ms",
               "prefix_2048_ttft_p95_ms", "prefix_6144_ttft_p95_ms"]
    return dict(
        files={name: digest((directory / name).read_bytes())
               for name in ("matched-replays.zip", "identity.json", "summary.json")},
        warmup=agreement([p for p in pairs if p["warmup"]]), measured=agreement(timed),
        by_prefix={str(n): agreement([p for p in timed if p["prefix"] == n]) for n in (2048, 6144)},
        faster_rounds=sum(a["elapsed_s"] < b["elapsed_s"] for a, b in zip(*runs, strict=True)
                          if not a["warmup"]),
        relative_percent={k: round(100 * (sl[k] / lm[k] - 1), 6) for k in metrics})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=RESULTS)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    report = audit(args.directory)
    if args.source or args.wheel:
        report["build"] = verify_build(args.directory, args.source, args.wheel)
    print(json.dumps(report, indent=2))
