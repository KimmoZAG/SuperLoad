"""Build a serving plan from the first complete time window of a Bailian trace."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from itertools import groupby
from math import isfinite
from pathlib import Path
from random import Random

from macro.sharegpt_serving import BLOCK_SIZE, public_plan
from superload.cli import positive, write_json
from superload.integrations.prefix_store import page_keys


SOURCE_BLOCK_TOKENS = 16
BENCHMARK_REQUESTS = 672
BENCHMARK_SESSIONS = 192
WARMUP_REQUESTS = 129


def select_requests(rows, *, requests, sessions):
    rows = sorted(rows, key=lambda row: row["timestamp"])
    parents = {row["chat_id"]: row["parent_chat_id"] for row in rows}
    if len(parents) != len(rows):
        raise ValueError("trace chat IDs must be unique")
    roots = {}

    def session(chat):
        chain = {}
        while chat not in roots and parents.get(chat, -1) != -1:
            if chat in chain:
                raise ValueError("trace has a cycle in its chat ancestry")
            chain[chat] = None
            chat = parents[chat]
        root = roots.get(chat, chat)
        roots.update(dict.fromkeys(chain, root))
        return root

    selected = []
    selected_sessions = set()
    for _, arrivals in groupby(rows, key=lambda row: row["timestamp"]):
        for row in arrivals:
            root = session(row["chat_id"])
            selected.append((row, root))
            selected_sessions.add(root)
        if len(selected) >= requests and len(selected_sessions) >= sessions:
            return selected
    raise ValueError("the trace ends before the requested workload size")


@lru_cache(maxsize=65536)
def decode_block(block):
    # Content hashes encode equality of complete token blocks, not the original text.
    generator = Random(block)
    return tuple(generator.randrange(256, 8192) for _ in range(SOURCE_BLOCK_TOKENS))


def prompt_tokens(row):
    count = row["input_length"]
    hashes = row["hash_ids"]
    if count <= 0 or row["output_length"] <= 0 or len(hashes) * SOURCE_BLOCK_TOKENS < count:
        raise ValueError(f"cannot replay trace chat {row['chat_id']} with its published token counts")
    return [token for block in hashes for token in decode_block(block)][:count]


def build_plan(trace, model, *, requests=BENCHMARK_REQUESTS, sessions=BENCHMARK_SESSIONS,
               warmup=WARMUP_REQUESTS, time_scale=1.0):
    if not 0 < warmup < requests or not isfinite(time_scale) or time_scale <= 0:
        raise ValueError("expected a positive time scale and a warmup smaller than the workload")
    with trace.open(encoding="utf-8") as source:
        selected = select_requests((json.loads(line) for line in source), requests=requests, sessions=sessions)
    origin_s = selected[0][0]["timestamp"]
    seeds = {}
    seed_keys = set()
    shared_seed_ancestors = set()
    sessions_by_root = {}
    ordered = []
    for ordinal, (row, root) in enumerate(selected):
        tokens = prompt_tokens(row)
        blocks = (len(tokens) - 1) // BLOCK_SIZE
        keys = page_keys(tokens, BLOCK_SIZE, blocks)
        if ordinal < warmup and blocks:
            length = blocks * BLOCK_SIZE
            seeds.setdefault(keys[-1], {"blocks": blocks, "token_ids": tokens[:length + 1]})
            seed_keys.update(keys)
            shared_seed_ancestors.update(keys[:-1])
        request = {
            "id": f"trace-{row['chat_id']}",
            "trace_ordinal": ordinal,
            "arrival_ms": (row["timestamp"] - origin_s) * time_scale * 1000,
            "output_tokens": row["output_length"],
            "trimmed_tokens": 0,
            "token_ids": tokens,
            "request_type": row["type"],
            "blocks": blocks,
        }
        session = sessions_by_root.setdefault(root, {
            "record": root,
            "conversation": f"bailian-{root}",
            "arrival_ms": request["arrival_ms"],
            "requests": [],
        })
        session["requests"].append(request)
        ordered.append((request, keys))

    for request, keys in ordered:
        request["blocks"] = sum(digest in seed_keys for digest in keys)
    longest = max(len(request["token_ids"]) + request["output_tokens"] for request, _ in ordered)
    context = (longest + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
    return {
        "model": model,
        "dataset": trace.name,
        "block_size": BLOCK_SIZE,
        "session_rate": (len(sessions_by_root) - 1) * 1000 / ordered[-1][0]["arrival_ms"],
        "think_ms": 0,
        "max_context": context,
        "max_output": max(request["output_tokens"] for request, _ in ordered),
        "arrival_mode": "trace",
        "time_scale": time_scale,
        "trace_warmup_requests": warmup,
        "request_types": dict(Counter(row["type"] for row, _ in selected)),
        "sessions": list(sessions_by_root.values()),
        "seed_prompts": [seed for key, seed in seeds.items() if key not in shared_seed_ancestors],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model", default="/models/DeepSeek-V2-Lite")
    parser.add_argument("--time-scale", type=float, default=1.0)
    args = parser.parse_args()
    plan = build_plan(args.trace, args.model, time_scale=args.time_scale)
    destination = args.work / "serving-plan.json"
    if destination.exists():
        raise FileExistsError(destination)
    args.work.mkdir(parents=True, exist_ok=True)
    write_json(plan, destination)
    write_json(public_plan(plan), args.work / "public-serving-plan.json")
    (args.work / "warmup-count").write_text(f"{plan['trace_warmup_requests']}\n")


if __name__ == "__main__":
    main()
