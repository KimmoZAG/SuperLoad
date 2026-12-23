"""Paired single-NPU breakdown of native NZ reload paths at DeepSeek-V2-Lite page geometry."""

import argparse
import random
from dataclasses import asdict
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter_ns

from superload import Ascend, Geometry, ReloadScheduler
from superload.cli import write_json
from superload.hardware.preflight import require_idle
from superload.integrations.nz_stripes import NZPage, NZPrefixKey


class PairedScheduler(ReloadScheduler):
    """Let the consumer arrive once the donor read has been dispatched."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.donor_started = Event()
        self.consumer_submitted = Event()
        self.pair_in_flight = False

    def _enqueue(self, stage, chunk, executor, work, *args):
        if self.pair_in_flight and stage == "read" and chunk.request.pages == (0,):
            def read_donor(*arguments):
                self.donor_started.set()
                if not self.consumer_submitted.wait(15):
                    raise TimeoutError("consumer did not enter the paired run")
                return work(*arguments)

            super()._enqueue(stage, chunk, executor, read_donor, *args)
        else:
            super()._enqueue(stage, chunk, executor, work, *args)


def plane_spans(base, widths):
    spans = []
    for width in widths:
        spans.append((base, width))
        base += width
    return tuple(spans)


def measure(args):
    args.output.mkdir(parents=True, exist_ok=True)
    geometry = NZPage(128, 64, (128 * 512 * 2, 128 * 64 * 2) * 27)
    randomizer = random.Random(331)
    d = randomizer.randbytes(geometry.page_bytes)
    c = bytearray(geometry.page_bytes)
    geometry.restore(c, geometry.pack(d), geometry.pack(randomizer.randbytes(geometry.page_bytes), suffix=True))
    donor_key = (NZPrefixKey(b"shared-prefix", b"donor"),)
    target_key = (NZPrefixKey(b"shared-prefix", b"target"),)
    records = []

    with TemporaryDirectory(dir=args.data_dir, prefix="nz-prefix-") as directory:
        native = Path(directory) / "kv.bin"
        suffix = Path(directory) / "suffixes.bin"
        native.write_bytes(d + c)
        suffix.write_bytes(geometry.pack(d, suffix=True) + geometry.pack(c, suffix=True))
        page_bytes = geometry.page_bytes
        device = Ascend(args.device)
        spec = Geometry(layers=1, heads=1, head_dim=1, tokens=page_bytes // 2, dtype_bytes=1)
        cases = [("solo", False), ("hbm", False), ("hbm", True),
                 ("in_flight", False), ("in_flight", True)]
        require_idle(args.output)
        with device, device.allocate(page_bytes * 2) as target, PairedScheduler(
                native, geometry=spec, device=device, io="direct", chunk_pages=1, buffer_pages=3,
                buffer_count=1, byte_staging=True, stripe_path=suffix, stripe_bytes=geometry.suffix_bytes,
                nz_page=geometry, device_scatter_library=args.scatter_library) as scheduler:
            donor = plane_spans(target, geometry.plane_bytes)
            consumer = plane_spans(target + page_bytes, geometry.plane_bytes)
            for repeat in range(-1, args.repeats):
                randomizer.shuffle(cases)
                for scenario, enabled in cases:
                    in_flight = scenario == "in_flight"
                    scheduler.pair_in_flight = in_flight
                    scheduler.donor_started.clear()
                    scheduler.consumer_submitted.clear()
                    d_future = None
                    d2d_ns = 0
                    if scenario != "solo":
                        d_future = scheduler.submit_mixed((0,), (donor,), logical_pages=1,
                                                          prefix_keys=donor_key if enabled and in_flight else ())
                        if in_flight:
                            if not scheduler.donor_started.wait(15):
                                raise TimeoutError("donor read did not start")
                        else:
                            d_future.result(timeout=15)
                    start = perf_counter_ns()
                    if enabled and not in_flight:
                        scheduler.copy_nz_prefix(donor, consumer)
                        d2d_ns = perf_counter_ns() - start
                        destinations = geometry.spans(consumer, suffix=True)
                    else:
                        destinations = consumer
                    c_future = scheduler.submit_mixed((1,), (destinations,), logical_pages=1, submitted_ns=start,
                                                      prefix_keys=target_key if enabled and in_flight else ())
                    scheduler.consumer_submitted.set()
                    result = c_future.result(timeout=15)
                    if d_future is not None:
                        d_future.result(timeout=15)
                    expected = geometry.suffix_bytes if enabled else page_bytes
                    if result.storage_bytes != expected:
                        raise RuntimeError(f"unexpected C read volume, expected {expected}, got {result.storage_bytes}")
                    if result.shared_prefix_bytes != (geometry.prefix_bytes if enabled and in_flight else 0):
                        raise RuntimeError("in-flight prefix was not selected")
                    if d_future is not None and device.download(target, page_bytes) != d:
                        raise RuntimeError("native NZ donor bytes differ")
                    if device.download(target + page_bytes, page_bytes) != c:
                        raise RuntimeError("native NZ donor or consumer bytes differ")
                    if repeat >= 0:
                        records.append(dict(asdict(result), repeat=repeat, d2d_ns=d2d_ns, ready_ms=result.ready_ms,
                                            d2d_bytes=geometry.prefix_bytes if d2d_ns else 0,
                                            scenario=scenario, reuse=enabled))
    summary = {}
    fields = ("ready_ms", "storage_bytes", "bytes_copied", "d2d_bytes", "shared_prefix_bytes",
              "disk_ns", "host_cache_ns", "upload_ns", "d2d_ns")
    for scenario, enabled in cases:
        rows = [row for row in records if row["scenario"] == scenario and row["reuse"] == enabled]
        readiness = sorted(row["ready_ms"] for row in rows)
        summary[f"{scenario}-{'reuse' if enabled else 'full'}"] = {
            **{field: median(row[field] for row in rows) for field in fields},
            "ready_p95_ms": readiness[ceil(0.95 * len(readiness)) - 1],
        }
    for scenario in ("hbm", "in_flight"):
        full = {row["repeat"]: row["ready_ms"] for row in records if row["scenario"] == scenario and not row["reuse"]}
        deltas = [full[row["repeat"]] - row["ready_ms"] for row in records
                  if row["scenario"] == scenario and row["reuse"]]
        summary[f"{scenario}-reuse"].update(paired_savings_ms=median(deltas),
                                             faster_pairs=sum(delta > 0 for delta in deltas))
    write_json(records, args.output / "records.json")
    write_json(summary, args.output / "summary.json")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--scatter-library", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default="/tmp")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    measure(args)


if __name__ == "__main__":
    main()
