"""Replay the two adjacent Bailian windows with writes included in service time."""

import argparse
import asyncio
import json
import time
from pathlib import Path

from macro.qwen35_results import redact, require


def waves(jobs, single=False, verify=False):
    # Keep warm-up salted and separate, so no external snapshot exists at cold start.
    width = 1 if single else 8
    yield "warmup", 0, jobs[:width]
    if verify:
        phases = ["control", "verify", "control2"]
    else:
        phases = ["control", "cold", "repeat", "control2", "repeat2"]
    for phase in phases:
        for start in range(0, len(jobs), width):
            yield phase, start // width, jobs[start:start + width]


async def complete(session, url, job, salted):
    body = dict(model="q35", prompt=job["prompt"], max_tokens=16, temperature=0,
                ignore_eos=True, stream=True, return_token_ids=True,
                stream_options={"include_usage": True})
    if salted:
        body["cache_salt"] = job["sha256"]
    tokens = []
    start = time.perf_counter()
    async with session.post(url + "/v1/completions", json=body) as response:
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
    require(len(tokens) == 16, "unexpected generation length")
    result = dict(record=job["record"], sha256=job["sha256"], request_id=event["id"],
                  prompt_tokens=len(job["prompt"]), ttft_ms=(first-start)*1000,
                  latency_ms=(end-start)*1000, tokens=tokens)
    redact(result)
    return result


async def replay(args):
    import aiohttp

    base = json.loads((args.directory / "dynamic-plan.json").read_bytes())
    hold = json.loads((args.directory / "hold4.json").read_bytes())
    jobs = [j for j in base if not j["warmup"]] + hold
    require([j["record"] for j in jobs] == list(range(129, 193)), "expected two adjacent windows")
    if args.single:
        require(args.verify, "serial probes require a sealed store")
        jobs = [j for j in jobs if len(j["prompt"]) >= 4096 or j["record"] == 143]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        with args.out.open("x", encoding="utf-8") as output:
            for phase, wave, group in waves(jobs, args.single, args.verify):
                async with session.post(args.url + "/reset_prefix_cache") as response:
                    response.raise_for_status()
                salted = phase == "warmup" or phase.startswith("control")
                start = time.perf_counter()
                batch = await asyncio.gather(*(complete(session, args.url, j, salted) for j in group))
                elapsed = time.perf_counter() - start
                row = dict(phase=phase, wave=wave, elapsed_s=elapsed, requests=batch)
                print(json.dumps(row), file=output, flush=True)
                print(phase, wave, round(elapsed, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18355")
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(replay(parser.parse_args()))
