"""Recompute the native-NZ vs first-stripe-repair table from measurements.zip."""

import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ARMS = ("native-full", "hybrid-repair")
WORKLOADS = ("tool-agent", "mooncake-conversation", "qwen-to-b", "qwen-to-c", "freeinference")


def main():
    with ZipFile(HERE / "measurements.zip") as archive:
        names = archive.namelist()
        hybrid = json.loads(archive.read("hybrid/full/summary.json"))
        striped = json.loads(archive.read("all-striped/full/summary.json")) if \
            "all-striped/full/summary.json" in names else None
    checked = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    if checked != hybrid:
        print("MISMATCH: summary.json differs from hybrid/full/summary.json inside the archive")
        return 1
    print(f"verified_nz_pages={sum(hybrid['verified_nz_pages'].values())} rounds={hybrid['rounds']}")
    print(f"{'workload':22s} {'gap':>4s} " + " ".join(f"{a + ' small P95':>24s}" for a in ARMS)
          + f" {'change':>8s}")
    for workload in WORKLOADS:
        for gap in ("0", "25"):
            row = hybrid["summary"][workload][gap]
            values = [row[a]["small"]["ready_p95_ms"] for a in ARMS]
            change = (values[1] - values[0]) / values[0] * 100
            print(f"{workload:22s} {gap:>4s} " + " ".join(f"{v:24.2f}" for v in values)
                  + f" {change:+7.1f}%")
    if striped is not None:
        print("\nall-striped 对照（旧的全条带布局）:")
        for workload in WORKLOADS:
            row = striped["summary"][workload]["25"]
            print(f"  {workload:22s} large upload/read: "
                  + " ".join(f"{a}={row[a]['large']['read_calls']}" for a in row))
    print(f"OK {HERE.name}: summary.json reproduces from measurements.zip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
