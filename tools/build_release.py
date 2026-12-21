"""Build a pinned plugin and an offline ShareGPT audit kit. No publish credentials needed."""

import argparse
import gzip
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email.parser import BytesParser
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = "3a6920f02d92c2e9fce45e4d6240af6a64396368"
RESULT = "macro/results/qwen35-tp2+sharegpt"
KIT = [
    "macro/__init__.py",
    "macro/qwen35_results.py",
    "macro/qwen35_sharegpt_results.py",
    "macro/qwen35_sharegpt_audit.py",
] + [
    f"{RESULT}/{name}"
    for name in (
        "identity.json",
        "matched-replays.zip",
        "summary.json",
        "source.json",
        "audit.json",
    )
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def export(repo, commit, dest, *paths):
    # Export committed bytes, excluding working tree changes and local build products.
    data = git(repo, "archive", "--format=zip", commit, "--", *paths)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(dest)


def verify_wheel(path, lock):
    """Compare the rebuilt payload, independently of the historical wheel digest."""
    with zipfile.ZipFile(path) as z:
        dist = f"superload_kv-{lock['version']}.dist-info"
        expected = set(lock["package_sha256"]) | {
            f"{dist}/{name}"
            for name in ("METADATA", "WHEEL", "entry_points.txt", "top_level.txt", "RECORD")
        }
        if set(z.namelist()) != expected or len(z.namelist()) != len(expected):
            raise ValueError("unexpected or duplicate wheel members")
        info = BytesParser().parsebytes(z.read(f"{dist}/METADATA"))
        if info["Name"] != "superload-kv" or info["Version"] != lock["version"]:
            raise ValueError("wheel identity mismatch")
        for name, digest in lock["package_sha256"].items():
            if sha(z.read(name)) != digest:
                raise ValueError(f"wheel content mismatch: {name}")


def normalize_sdist(path, epoch):
    """Remove build host ownership and timestamps without changing source bytes."""
    raw = path.read_bytes()
    with (
        tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as source,
        path.open("wb") as stream,
        gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=epoch) as gz,
        tarfile.open(fileobj=gz, mode="w|") as dest,
    ):
        for member in sorted(source, key=lambda m: m.name):
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"unexpected source member: {member.name}")
            member.mtime = epoch
            member.pax_headers = {}
            member.uid = member.gid = 0
            member.uname = member.gname = ""
            member.mode = 0o755 if member.isdir() else 0o644
            dest.addfile(member, source.extractfile(member) if member.isfile() else None)


def audit_kit(kit, source):
    # Use the research repo's actual verifier in isolation, not a second formula here.
    raw = subprocess.check_output(
        [
            sys.executable,
            "-E",
            "-S",
            "-B",
            "-m",
            "macro.qwen35_sharegpt_audit",
            "--source",
            str(source),
        ],
        cwd=kit,
    )
    report = json.loads(raw)
    build = report.pop("build")
    if not build["checked_source"] or report != json.loads(
        (kit / RESULT / "audit.json").read_bytes()
    ):
        raise ValueError("source or paired replay audit mismatch")


def assemble(research, temp):
    kit, source, dist = temp / "audit", temp / "plugin", temp / "dist"
    export(research, RESEARCH, kit, *KIT)
    lock = json.loads((kit / RESULT / "source.json").read_bytes())
    commit = lock["commit"]
    if git(ROOT, "rev-parse", commit + "^{tree}").decode().strip() != lock["tree"]:
        raise ValueError("plugin tree mismatch")
    export(ROOT, commit, source)
    audit_kit(kit, source)

    epoch = int(git(ROOT, "show", "-s", "--format=%ct", commit))
    subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(dist)],
        cwd=source,
        check=True,
        env={
            **os.environ,
            "SOURCE_DATE_EPOCH": str(epoch),
            "PYTHONHASHSEED": "0",
            "PYTHONUTF8": "1",
        },
    )
    (wheel,) = dist.glob("*.whl")
    (sdist,) = dist.glob("*.tar.gz")
    verify_wheel(wheel, lock)
    normalize_sdist(sdist, epoch)

    with zipfile.ZipFile(dist / "qwen35-tp2-sharegpt-audit.zip", "w") as z:
        for name in ["README.md", *KIT]:
            file = ROOT / "tools/replay-kit.md" if name == "README.md" else kit / name
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, file.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)

    identity = json.loads((kit / RESULT / "identity.json").read_bytes())["systems"]["SuperLoad"]
    record = {
        "plugin": {key: lock[key] for key in ("repo", "version", "commit", "tree")},
        "research": {
            "repo": "https://github.com/KimmoZAG/SuperLoad",
            "commit": RESEARCH,
            "path": RESULT,
            "scope": "diagnostic-only",
        },
        "recorded_wheel": {"sha256": identity["plugin_wheel_sha256"], "archived": False},
        "rebuilt_wheel": {
            "file": wheel.name,
            "sha256": sha(wheel.read_bytes()),
            "verified_package_files": len(lock["package_sha256"]),
        },
        "build": {
            "python": platform.python_version(),
            "system": platform.system(),
            "source_date_epoch": epoch,
            "packages": {
                p: version(p)
                for p in ("build", "setuptools", "wheel", "packaging", "pyproject_hooks")
            },
        },
    }
    (dist / "provenance.json").write_bytes((json.dumps(record, indent=2) + "\n").encode())
    sums = "".join(f"{sha(p.read_bytes())}  {p.name}\n" for p in sorted(dist.iterdir()))
    (dist / "SHA256SUMS").write_bytes(sums.encode("ascii"))
    return dist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--research", type=Path, required=True, help="local KimmoZAG/SuperLoad clone"
    )
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output directory")
    with tempfile.TemporaryDirectory() as work:
        dist = assemble(args.research, Path(work).resolve())
        shutil.copytree(dist, args.out)
        print((dist / "SHA256SUMS").read_text(encoding="ascii"), end="")


if __name__ == "__main__":
    main()
