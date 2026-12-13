"""Rebuild the TP2 dynamic snapshot study from the anonymous Bailian trace."""
import argparse
import hashlib
import json
from pathlib import Path

from macro.bailian_serving_plan import prompt_tokens
from superload.integrations.dynamic import DynamicConfig, Entry, RecentPrefixes

REVISION = "5f7439c51ec248a0c585f7d90a41a6f57773b912"
TRACE_SHA = "07cedc9ed8aff301994ac68ed4aede8123b7603673575eeba9dd677de663db17"
WARMUP = 129
LIMIT = 12288


def read_trace(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRACE_SHA:
        raise ValueError("expected the pinned qwen_traceA_blksz_16.jsonl")
    rows = sorted(map(json.loads, raw.splitlines()), key=lambda row: row["timestamp"])[:672]
    if [r["chat_id"] for r in rows] != list(range(672)):
        raise ValueError("unexpected request IDs")
    return rows


def project(rows, stride, *, dynamic, capacity, second_touch=False):
    """Serial, storage-only projection. Key equality requires every preceding block."""
    store, hits, lengths = set(), [], set()
    pages = 0
    skipped = []
    first_writes = 0
    history = RecentPrefixes(stride) if second_touch else None
    for i, r in enumerate(rows):
        n = r["input_length"]
        if n + 16 > LIMIT:
            skipped.append(i)
            continue
        hashes = tuple(r["hash_ids"])
        if len(hashes)*16 < n:
            raise ValueError("short trace row")
        match = max((k for k in lengths if k < n and (k, hashes[:k//16]) in store), default=0)
        if i >= WARMUP and match:
            hits.append((i, match))
        if i >= WARMUP and not dynamic:
            continue
        if history is not None and not history.observe(prompt_tokens(r)):
            continue
        length = DynamicConfig.boundary_for(n, stride)
        key = (length, hashes[:length//16])
        cost = Entry("", length, 0).blocks
        if length and key not in store and pages+cost <= capacity:
            store.add(key)
            lengths.add(length)
            pages += cost
            first_writes += int(WARMUP <= i < WARMUP+32)
    return dict(skipped=skipped, hits=len(hits), matched_tokens=sum(k for _, k in hits),
                snapshots=len(store), mib_per_rank=pages,
                first_32_writes=first_writes,
                first_32_hits=[[i, k] for i, k in hits if i < WARMUP+32])


def project_all(rows):
    result = {f"{mode}_{stride}_{limit}": project(rows, stride, dynamic=mode == "dynamic", capacity=limit)
              for mode in ("static", "dynamic") for stride in (2048, 1024, 512, 256, 128)
              for limit in (8192, 32768)}
    result["second_touch_128_8192"] = project(rows, 128, dynamic=True, capacity=8192, second_touch=True)
    return result


def build_plan(rows):
    from superload.integrations.prefix_store import prefix_key

    plan = []
    for i, row in enumerate(rows[:WARMUP + 32]):
        prompt = prompt_tokens(row)
        if len(prompt)+16 > LIMIT:
            continue
        plan.append(dict(record=i, prompt=prompt, sha256=prefix_key(prompt, len(prompt)),
                         warmup=i < WARMUP, type=row["type"]))
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--plan", type=Path, help="private replay inputs, do not publish")
    args = parser.parse_args()
    rows = read_trace(args.trace)
    if args.plan:
        with args.plan.open("x", encoding="utf-8") as out:
            json.dump(build_plan(rows), out, separators=(",", ":"))
    print(json.dumps(project_all(rows), indent=2))
