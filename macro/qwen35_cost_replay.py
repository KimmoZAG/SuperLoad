"""Balanced, within-wave comparisons for a sealed Qwen3.5 TP2 prefix store."""

import argparse
import asyncio
import json
import time
from pathlib import Path

from macro.qwen35_results import redact, require

ARMS = ("native", "all", "size", "cost")
# Williams design. Each ordered transition occurs exactly once in the four rows.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def schedule():
    # Round zero warms all paths and is retained but never scored.
    for epoch in range(5):
        for wave in range(8):
            for position, slot in enumerate(ORDERS[(epoch + wave) % 4]):
                yield epoch, wave, position, ARMS[slot]


def build_inputs(trace, directory):
    from macro.bailian_serving_plan import prompt_tokens
    from macro.qwen35_dynamic_plan import build_plan, read_trace
    from superload.integrations.prefix_store import prefix_key

    rows = read_trace(trace)
    hold = []
    for i, row in enumerate(rows[161:193], 161):
        tokens = prompt_tokens(row)
        hold.append(dict(record=i, prompt=tokens, sha256=prefix_key(tokens, len(tokens))))
    for filename, plan in (("dynamic-plan.json", build_plan(rows)), ("hold4.json", hold)):
        with (directory / filename).open("x", encoding="utf-8") as output:
            json.dump(plan, output, separators=(",", ":"))


async def replay(args):
    import aiohttp

    base = json.loads((args.directory / "dynamic-plan.json").read_bytes())
    hold = json.loads((args.directory / "hold4.json").read_bytes())
    jobs = [j for j in base if not j["warmup"]] + hold
    require([j["record"] for j in jobs] == list(range(129, 193)), "expected two adjacent windows")
    if args.populate:
        jobs = base

    async def one(job, arm):
        n = 1 if args.populate else 16
        body = dict(model="q35", prompt=job["prompt"], max_tokens=n, temperature=0, ignore_eos=True,
                    stream=True, return_token_ids=True, stream_options={"include_usage": True})
        if arm == "native":
            body["cache_salt"] = job["sha256"]
        elif not args.populate:
            body["kv_transfer_params"] = {"cost_trial": arm}
        tokens = []
        start = time.perf_counter()
        async with session.post(args.url + "/v1/completions", json=body) as response:
            response.raise_for_status()
            async for raw in response.content:
                if not raw.startswith(b"data: ") or raw.strip() == b"data: [DONE]":
                    continue
                event = json.loads(raw[6:])
                require("error" not in event, "generation failed")
                for choice in event["choices"]:
                    chunk = choice.get("token_ids") or []
                    if chunk and not tokens:
                        first = time.perf_counter()
                    tokens.extend(chunk)
        end = time.perf_counter()
        require(len(tokens) == n, "wrong output length")
        result = dict(record=job["record"], sha256=job["sha256"], request_id=event["id"],
                      prompt_tokens=len(job["prompt"]), ttft_ms=(first-start)*1000,
                      latency_ms=(end-start)*1000, tokens=tokens)
        redact(result)
        return result

    batches = ((e, w, p, a, jobs[w*8:w*8+8]) for e, w, p, a in schedule())
    if args.populate:
        batches = ((0, i//8, 0, phase, part[i:i+8])
                   for phase, part in (("warm", jobs[:-32]), ("first", jobs[-32:]))
                   for i in range(0, len(part), 8))
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        with args.out.open("x", encoding="utf-8") as output:
            for epoch, wave, position, arm, group in batches:
                async with session.post(args.url + "/reset_prefix_cache") as response:
                    response.raise_for_status()
                start = time.perf_counter()
                batch = await asyncio.gather(*(one(job, arm) for job in group))
                elapsed = time.perf_counter()-start
                row = dict(phase=arm, wave=wave, elapsed_s=elapsed, requests=batch)
                if not args.populate:
                    row.update(epoch=epoch, position=position)
                print(json.dumps(row), file=output, flush=True)
                print(epoch, wave, arm, round(elapsed, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18355")
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--populate", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("trial.jsonl"))
    args = parser.parse_args()
    if args.trace:
        build_inputs(args.trace, args.directory)
    else:
        asyncio.run(replay(args))
