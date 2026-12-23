"""Replay a bounded anonymous Bailian window against a private TP2 dev service."""

import argparse
import asyncio
import json
import time
from pathlib import Path

from macro.qwen35_results import redact, require


async def replay(args):
    import aiohttp

    jobs = json.loads(args.plan.read_bytes())
    warm = [j for j in jobs if j["warmup"]]
    timed = [j for j in jobs if not j["warmup"]]
    require(len(warm) == 126 and [j["record"] for j in timed] == list(range(129, 161)), "wrong plan")

    async def one(job, phase):
        n = 1 if phase == "warm" else 16
        body = dict(model="q35", prompt=job["prompt"], max_tokens=n, temperature=0, ignore_eos=True,
                    stream=True, return_token_ids=True, stream_options={"include_usage": True})
        if phase.startswith("native"):
            body["cache_salt"] = job["sha256"]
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

    phases = ("restart",) if args.restart else ("warm", "native1", "first", "repeat", "native2")
    if args.paired:
        phases = ("native0", "load0", "native1", "load1", "load2", "native2")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        with args.out.open("x", encoding="utf-8") as output:
            for phase in phases:
                group = warm if phase == "warm" else timed
                for i in range(0, len(group), 8):
                    async with session.post(args.url + "/reset_prefix_cache") as response:
                        response.raise_for_status()
                    start = time.perf_counter()
                    batch = await asyncio.gather(*(one(job, phase) for job in group[i:i+8]))
                    row = dict(phase=phase, wave=i//8, elapsed_s=time.perf_counter()-start, requests=batch)
                    print(json.dumps(row), file=output, flush=True)
                    print(phase, i//8, round(row["elapsed_s"], 3), [round(j["ttft_ms"]) for j in batch],
                          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18355")
    parser.add_argument("--plan", type=Path, default=Path("dynamic-plan.json"))
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--restart", action="store_true")
    group.add_argument("--paired", action="store_true")
    asyncio.run(replay(parser.parse_args()))
