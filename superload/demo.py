"""Compare the installed library's two policies on the same synthetic replay."""

import argparse
import ctypes as C
import math
import tempfile
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from . import CPU, Ascend, Geometry, ReloadScheduler
from .cli import positive, write_json
from .dataset.corpus import page_bytes


MIB = 1 << 20
# (arrival offset in ms, number of pages). Three long requests and five short requests.
WORKLOAD = ((0, 24), (25, 1), (27, 2), (30, 20), (37, 4), (45, 2), (48, 16), (54, 1))
SHORT_PAGES = 4


class TimedCPU(CPU):
    """Add a fixed-bandwidth copy delay while still copying and checking real bytes."""

    def __init__(self, mib_per_second):
        self.bytes_per_second = mib_per_second * MIB

    def upload(self, dest, source, size):
        time.sleep(size / self.bytes_per_second)
        super().upload(dest, source, size)


def replay(path, geometry, device, destination, policy, io):
    futures = []
    page = 0
    # Each policy starts from cleared memory so an omitted transfer fails readback.
    zeros = C.create_string_buffer(geometry.page_bytes)
    upload = CPU.upload if isinstance(device, CPU) else device.upload
    for offset in range(0, path.stat().st_size, geometry.page_bytes):
        upload(destination + offset, C.addressof(zeros), geometry.page_bytes)
    with ReloadScheduler(path, geometry=geometry, device=device, policy=policy, io=io,
                         short_pages=SHORT_PAGES) as scheduler:
        start = time.perf_counter_ns()
        for arrival_ms, pages in WORKLOAD:
            remaining = (start + arrival_ms * 1_000_000 - time.perf_counter_ns()) / 1e9
            if remaining > 0:
                time.sleep(remaining)
            future = scheduler.submit(range(page, page + pages), destination + page * geometry.page_bytes)
            futures.append(future)
            page += pages
        results = [future.result() for future in futures]

    rows = [
        {**asdict(result), "ready_ms": result.ready_ms, "planned_arrival_ms": arrival_ms,
         "actual_arrival_ms": (result.submitted_ns - start) / 1e6,
         "group": "low" if pages <= SHORT_PAGES else "high"}
        for (arrival_ms, pages), result in zip(WORKLOAD, results)
    ]
    # Check the entire destination in bounded chunks, outside the timed interval.
    verified_bytes = 0
    with path.open("rb") as expected:
        for data in iter(lambda: expected.read(geometry.page_bytes), b""):
            if device.download(destination + verified_bytes, len(data)) != data:
                raise RuntimeError(f"{policy} data mismatch at byte {verified_bytes}")
            verified_bytes += len(data)
    return {"requests": rows, "verified_bytes": verified_bytes,
            "elapsed_ms": (max(result.ready_ns for result in results) - results[0].submitted_ns) / 1e6}


def summarize(trials):
    metrics = {}
    for group in ("low", "high"):
        samples = sorted(row["ready_ms"] for trial in trials for row in trial["requests"] if row["group"] == group)
        metrics[f"{group}_p95_ms"] = samples[math.ceil(.95 * len(samples)) - 1]
    metrics["throughput_gib_s"] = (
        sum(trial["verified_bytes"] for trial in trials) / (1 << 30) /
        (sum(trial["elapsed_ms"] for trial in trials) / 1000)
    )
    metrics["first_trial_completion_order"] = [
        row["request_id"] for row in sorted(trials[0]["requests"], key=lambda row: row["ready_ns"])
    ]
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu demo or logical Ascend NPU index (e.g. 0)")
    parser.add_argument("--io", choices=("buffered", "direct"), default="buffered")
    parser.add_argument("--repeat", type=positive, default=3)
    parser.add_argument("--cpu-copy-mib-s", type=positive, default=100, help="simulated CPU copy rate")
    parser.add_argument("--work-dir", type=Path, help="parent directory for the temporary KV file")
    parser.add_argument("--output", type=Path, help="write per-request results and verification counts to JSON")
    args = parser.parse_args()
    cpu = args.device == "cpu"
    if not cpu and not args.device.isdecimal():
        parser.error("--device must be cpu or a nonnegative Ascend device index")
    geometry = Geometry(tokens=16 if cpu else 512)
    count = sum(pages for _, pages in WORKLOAD)
    backend = TimedCPU(args.cpu_copy_mib_s) if cpu else Ascend(int(args.device))
    trials = {"fifo": [], "superload": []}
    with ExitStack() as stack:
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=args.work_dir)))
        path = work / "page-first.bin"
        with path.open("wb") as file:
            for page in range(count):
                file.write(page_bytes(42, page, geometry.page_bytes))
        device = stack.enter_context(backend)
        destination = stack.enter_context(device.allocate(count * geometry.page_bytes))
        policies = tuple(trials)
        for trial in range(args.repeat):
            for policy in policies if trial % 2 == 0 else reversed(policies):
                trials[policy].append(replay(path, geometry, device, destination, policy, args.io))
    metrics = {policy: summarize(rows) for policy, rows in trials.items()}
    print(f"{'CPU demo with simulated copy delay' if cpu else 'Ascend HBM'} | {args.io} | "
          f"{len(WORKLOAD)} requests x {args.repeat} rounds per policy")
    print(f"{'Policy':<10} {'Low ready P95 (ms)':>20} {'High ready P95 (ms)':>20} {'Batch GiB/s':>12}  Completion order")
    for policy, scores in metrics.items():
        order = ",".join(map(str, scores["first_trial_completion_order"]))
        print(f"{policy:<10} {scores['low_p95_ms']:>20.2f} {scores['high_p95_ms']:>20.2f} "
              f"{scores['throughput_gib_s']:>12.3f}  {order}")
    if args.output:
        write_json({"backend": "cpu-simulated-copy" if cpu else "ascend", "device": args.device,
                    "cpu_copy_mib_s": args.cpu_copy_mib_s if cpu else None,
                    "io": args.io, "page_bytes": geometry.page_bytes, "short_pages": SHORT_PAGES,
                    "metrics": metrics, "trials": trials}, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
