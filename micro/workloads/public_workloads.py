"""Plan matched storage reloads from public prefix-cache traces."""

import argparse
import json
import random
import struct
from hashlib import blake2b
from itertools import groupby
from pathlib import Path

from superload.cli import positive, write_json
from superload.dataset.prefix import GEOMETRY, PRIMARY, replay


SOURCES = ("mooncake-conversation", "qwen-to-b", "qwen-to-c", "freeinference")
WINDOW_MS = 3000
WARMUP_WINDOWS = 100
SAMPLE_PAIRS = 16
SAMPLE_SEED = 20261128
SOURCE_BLOCK_TOKENS = 16
BLOCKS_PER_PAGE = GEOMETRY.tokens // SOURCE_BLOCK_TOKENS
PAGE_HASHES = struct.Struct(f"<{BLOCKS_PER_PAGE}Q")


def qwen_pages(blocks):
    """Turn independently hashed content blocks into cumulative prefixes."""
    prefix = b""
    for offset in range(0, len(blocks) - BLOCKS_PER_PAGE + 1, BLOCKS_PER_PAGE):
        content = PAGE_HASHES.pack(*blocks[offset:offset + BLOCKS_PER_PAGE])
        prefix = blake2b(prefix + content, digest_size=16).digest()
        yield prefix


def freeinference_requests(session, week):
    for request in session["requests"]:
        namespace = week, request.get("model"), request.get("provider")
        pages = tuple((namespace, block) for block in
                      request["block_ids"][BLOCKS_PER_PAGE - 1::BLOCKS_PER_PAGE])
        yield request["start_ms"], pages
        for tool in request.get("tool_calls", []):
            child = tool.get("subagent")
            if child is not None:
                yield from freeinference_requests(child, week)


def source_requests(lines, source):
    for line in lines:
        row = json.loads(line)
        if source == "mooncake-conversation":
            yield row["timestamp"], tuple(row["hash_ids"])
        elif source.startswith("qwen-"):
            yield round(row["timestamp"] * 1000), tuple(qwen_pages(row["hash_ids"]))
        else:
            yield from freeinference_requests(row, row["week"])


def make_windows(requests, width):
    requests.sort(key=lambda request: request[0])
    if not requests:
        raise ValueError("trace has no requests")
    origin = requests[0][0]
    ids = {}
    windows = []
    for slot, batch in groupby(requests, key=lambda request: (request[0] - origin) // width):
        pages = [tuple(ids.setdefault(page, len(ids)) for page in pages)
                 for _, pages in batch]
        windows.append((slot * width, pages))
    return windows


def build_plan(lines, source, trace_file, *, window_ms=WINDOW_MS, warmup=WARMUP_WINDOWS,
               sample=SAMPLE_PAIRS, seed=SAMPLE_SEED):
    requests = list(source_requests(lines, source))
    request_count = len(requests)
    windows = make_windows(requests, window_ms)
    del requests
    if not 0 <= warmup < len(windows):
        raise ValueError("warmup must leave at least one active window")

    capacities = tuple(value * (1 << 30) // GEOMETRY.page_bytes for value in PRIMARY)
    counts, histogram, candidates = replay(windows, capacities, warmup, 0, audit_sharing=True)
    rng = random.Random(seed)
    chosen = [(timestamp, *rng.choice(pairs))
              for timestamp, pairs in sorted(rng.sample(candidates, min(sample, len(candidates))))]
    pages = sorted({page for _, small, large in chosen for page in (*small, *large)})
    indices = {page: idx for idx, page in enumerate(pages)}
    return {
        "schema": 1,
        "workload": "public-prefix-comparison",
        "source": source,
        "trace_file": trace_file,
        "requests": request_count,
        "source_windows": len(windows),
        "window_ms": window_ms,
        "warmup_windows": warmup,
        "capacity_gib": PRIMARY,
        "order_seed": 0,
        "sample_seed": seed,
        "page_bytes": GEOMETRY.page_bytes,
        "file_page_hashes": pages,
        "counts": counts,
        "storage_block_histogram": histogram,
        "pairs": [
            {"timestamp_ms": time, "small": [indices[page] for page in small],
             "large": [indices[page] for page in large]}
            for time, small, large in chosen
        ],
    }


def build(args):
    with args.trace.open(encoding="utf-8") as lines:
        plan = build_plan(lines, args.source, args.trace.name, window_ms=args.window_ms,
                          warmup=args.warmup, sample=args.sample, seed=args.seed)
    return restrict_high(plan, args.max_high_mib << 20) if args.max_high_mib else plan


def restrict_high(plan, limit):
    selected = [(index, pair) for index, pair in enumerate(plan["pairs"])
                if len(pair["large"]) * plan["page_bytes"] <= limit]
    used = sorted({page for _, pair in selected for role in ("small", "large") for page in pair[role]})
    dense = {page: index for index, page in enumerate(used)}
    return {
        **plan,
        "max_high_reload_bytes": limit,
        "all_sampled_pairs": len(plan["pairs"]),
        "selected_original_indices": [index for index, _ in selected],
        "file_page_hashes": [plan["file_page_hashes"][page] for page in used],
        "pairs": [{**pair, **{role: [dense[page] for page in pair[role]]
                              for role in ("small", "large")}} for _, pair in selected],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=SOURCES, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-ms", type=positive, default=WINDOW_MS)
    parser.add_argument("--warmup", type=int, default=WARMUP_WINDOWS)
    parser.add_argument("--sample", type=positive, default=SAMPLE_PAIRS)
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument("--max-high-mib", type=positive)
    args = parser.parse_args()
    write_json(build(args), args.output)


if __name__ == "__main__":
    main()
