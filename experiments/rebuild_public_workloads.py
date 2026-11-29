"""Rebuild the published public-trace plans from checksum-pinned inputs."""

import json
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from superload.cli import write_json

from .public_workloads import SOURCES, build_plan, restrict_high


SOURCES_MANIFEST = Path(__file__).with_name("public-workloads-sources.json")


def verify_checksum(chunks, expected, label):
    digest = sha256()
    for chunk in chunks:
        digest.update(chunk)
        yield chunk
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {label}")


def rebuild_trace(slug, source, directory):
    trace_file = source["trace_file"]
    decoded_digest = source.get("decoded_sha256")
    download = directory / (f"{trace_file}.zst" if decoded_digest else trace_file)
    subprocess.run([
        "curl", "--fail", "--location", "--retry", "2", "--max-time", "180", "--silent", "--show-error",
        "--output", str(download), source["url"],
    ], check=True)
    with download.open("rb") as stream:
        for _ in verify_checksum(iter(lambda: stream.read(1 << 20), b""), source["sha256"], download.name):
            pass
    if decoded_digest is None:
        with download.open("rb") as lines:
            return build_plan(lines, slug, trace_file)

    with subprocess.Popen(["zstd", "-dc", str(download)], stdout=subprocess.PIPE) as decoder:
        lines = verify_checksum(decoder.stdout, decoded_digest, trace_file)
        plan = build_plan(lines, slug, trace_file)
        status = decoder.wait()
        if status:
            raise subprocess.CalledProcessError(status, decoder.args)
        return plan


def rebuild_public_workloads(reference, output):
    sources = json.loads(SOURCES_MANIFEST.read_bytes())
    if set(sources) != set(SOURCES):
        raise ValueError("the source manifest must cover all four published workloads")
    verified = {}
    with TemporaryDirectory(prefix="superload-public-traces-") as temporary:
        directory = Path(temporary)
        for slug in SOURCES:
            source = sources[slug]
            print(f"Rebuilding {slug} from its pinned trace", flush=True)
            plan = rebuild_trace(slug, source, directory)
            plans = {"plan.json": plan}
            if "max_high_mib" in source:
                plans = {"full-cohort-plan.json": plan,
                         "plan.json": restrict_high(plan, source["max_high_mib"] << 20)}
            for name, candidate in plans.items():
                relative = Path(slug) / name
                scratch = directory / relative
                write_json(candidate, scratch)
                if scratch.read_bytes() != (reference / relative).read_bytes():
                    raise ValueError(f"rebuilt {relative.as_posix()} differs from the published plan")
                verified[relative] = candidate

    for relative, plan in verified.items():
        write_json(plan, output / relative)
        print(f"{relative.as_posix()}: {len(plan['pairs'])} request pairs, byte-identical to the Release")
