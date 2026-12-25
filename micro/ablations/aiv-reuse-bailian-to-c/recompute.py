"""Recompute the published AIV and KV-reuse results from the measurements."""

import hashlib
import json
import math
from pathlib import Path
from statistics import median
from zipfile import ZipFile


def nearest_rank_p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def summarize_copy(windows):
    latencies = [
        job["ns"] / 1e6
        for window in windows
        for job in window["copies"]
        if job["copied"] and job["pages"] == 1 and job["targets"] == 1
        and job["segments"] == 72
    ]
    return {"copies": len(latencies), "copy_p50_ms": median(latencies)}


def summarize_reload(windows, page_bytes):
    events = [event for window in windows for event in window["events"]]
    latencies = [value for window in windows for value in window["ready_ms"]]
    low = [value for window in windows
           for event, value in zip(window["events"], window["ready_ms"], strict=True)
           if (8 << 20) <= event["pages"] * page_bytes <= (32 << 20)]
    hbm_bytes = sum(event["bytes_copied"] for event in events)
    shared_upload_bytes = sum(event["shared_upload_bytes"] for event in events)
    return {
        "windows": len(windows),
        "requests": len(events),
        "storage_bytes": sum(event["storage_bytes"] for event in events),
        "dram_kv_payload_bytes": hbm_bytes - shared_upload_bytes,
        "hbm_bytes": hbm_bytes,
        "ready_p50_ms": median(latencies),
        "ready_p95_ms": nearest_rank_p95(latencies),
        "pair_ready_p50_ms": median(window["pair_ms"] for window in windows),
        "low_reload_requests": len(low),
        "low_reload_max_ms": max(low),
    }


def main():
    path = Path(__file__).with_name("measurements.zip")
    with ZipFile(path) as archive:
        dma = json.loads(archive.read("direct-dma-results.json"))
        reuse = json.loads(archive.read("aiv-reuse-results.json"))
    summary = {
        "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "dataset": dma["dataset"],
        "page_bytes": dma["page_bytes"],
        "dma_vs_aiv": {
            method: summarize_copy(dma["results"][method])
            for method in ("direct_dma_queued", "shared_reads_and_aiv")
        },
        "reuse_ablation": {
            method: summarize_reload(windows, reuse["page_bytes"])
            for method, windows in reuse["results"].items()
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
