"""Recompute summary.json from measurements.zip and verify the checked-in copy."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from micro.workloads.summarize_results import summarize_archive  # noqa: E402


def main():
    release = json.loads((HERE / "release.json").read_text(encoding="utf-8"))
    expected = summarize_archive(HERE / "measurements.zip", release)
    if "--write" in sys.argv:
        (HERE / "summary.json").write_text(
            json.dumps(expected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print("wrote", HERE / "summary.json")
        return 0
    actual = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    if actual != expected:
        print("MISMATCH: summary.json does not reproduce from measurements.zip")
        return 1
    print(f"OK {HERE.name}: summary.json reproduces from measurements.zip "
          f"(workloads: {', '.join(sorted(expected['workloads']))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
