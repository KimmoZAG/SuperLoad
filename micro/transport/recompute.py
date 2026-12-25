"""Rebuild summary.json from the queue-depth-one transport measurements."""

import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def main():
    with ZipFile(HERE / "measurements.zip") as archive:
        ordinary = json.loads(archive.read("results.json"))
        pinned = json.loads(archive.read("pinned/results.json"))
        capability = archive.read("nds-capability.txt").decode("utf-8", "replace").strip()
    summary = {
        "schema": 1,
        "device_index": ordinary["device_index"],
        "mount": ordinary["mount"],
        "queue_depth": ordinary["queue_depth"],
        "file_io": ordinary["file_io"],
        "resident_h2d": ordinary["resident_h2d"],
        "seed": ordinary["seed"],
        "corpus_file": ordinary["file"],
        "samples": {"ordinary": len(ordinary["samples"]), "pinned": len(pinned["samples"])},
        "ordinary": ordinary["summary"],
        "pinned": pinned["summary"],
        "nds_capability": capability,
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    if "--write" in __import__("sys").argv:
        (HERE / "summary.json").write_text(text, encoding="utf-8", newline="\n")
        print("wrote", HERE / "summary.json")
        return 0
    path = HERE / "summary.json"
    if not path.exists():
        print("MISSING: summary.json does not exist; run with --write to create it")
        return 1
    if path.read_text(encoding="utf-8") != text:
        print("MISMATCH: summary.json differs; rerun with --write")
        return 1
    for block, modes in (("ordinary", summary["ordinary"]), ("pinned", summary["pinned"])):
        for size, table in sorted(modes.items(), key=lambda item: int(item[0])):
            for mode, stats in sorted(table.items()):
                print(f"{block:9s} {int(size) // 1024:5d} KiB {mode:22s} "
                      f"p50={stats['p50_ms']:.4f} ms p95={stats['p95_ms']:.4f} ms "
                      f"{stats['amortized_gib_s']:.3f} GiB/s n={stats['samples']}")
    print(f"OK {HERE.name}: summary.json reproduces from measurements.zip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
