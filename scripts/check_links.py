"""Check every relative Markdown link and GitHub blob URL against the working tree."""
import argparse
import re
import sys
from pathlib import Path
from urllib.parse import unquote

LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
BLOB = re.compile(r"github\.com/KimmoZAG/SuperLoad/(?:blob|tree)/[^/]+/([^)\s\"'<>]+)")
SKIP_PREFIX = ("mailto:", "#", "http://", "https://")


def targets(text):
    for raw in LINK.findall(text):
        if raw.startswith(SKIP_PREFIX):
            continue
        yield unquote(raw.split("#")[0]), False
    for raw in BLOB.findall(text):
        yield unquote(raw.split("#")[0]), True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--skip", nargs="*", default=["build", "runs", ".git", "data", "node_modules"])
    args = parser.parse_args()
    root = args.root
    broken = checked = 0
    for path in sorted(root.rglob("*.md")):
        if any(part in args.skip for part in path.relative_to(root).parts):
            continue
        for target, is_blob in targets(path.read_text(encoding="utf-8")):
            if not target:
                continue
            checked += 1
            resolved = root / target if is_blob else (path.parent / target)
            if not resolved.exists():
                broken += 1
                print(f"BROKEN {'blob' if is_blob else 'link'}: {path.relative_to(root)} -> {target}")
    print(f"checked {checked} links, {broken} broken")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
