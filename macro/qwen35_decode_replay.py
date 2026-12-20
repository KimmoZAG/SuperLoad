"""Greedy TP2 replay with top-five scores and scheduler-aligned decode steps."""

import argparse
import asyncio
import json
import math
from pathlib import Path

from macro.qwen35_margins import digest
from macro.qwen35_mixed_replay import inputs
from macro.qwen35_results import redact, require

# Unique single-prefill mismatches in the previous two passes plus a long
# restored prompt and the two sensitive shared/by_state controls.
TARGETS = (137, 140, 150, 153, 161, 163, 176, 186, 191)


def plan(jobs):
    yield "warmup", 0, "shared", 0, jobs[:8]
    for rep in range(2):
        targets = TARGETS if not rep else reversed(TARGETS)
        for record in targets:
            yield "serial", rep, "single", (record - 129) // 8, [jobs[record - 129]]
        for i in (range(8) if not rep else reversed(range(8))):
            arms = [("shared", "control"), ("single", "control"),
                    ("single", "reload"), ("shared", "reload")]
            order = arms[i % 4:] + arms[:i % 4]
            for policy, phase in (order if not rep else reversed(order)):
                yield phase, rep, policy, i, jobs[i*8:i*8+8]


def scores(chosen, raw):
    ranked = {int(k.removeprefix("token_id:")): float(v) for k, v in raw.items()}
    require(len(ranked) >= 5 and chosen in ranked and all(math.isfinite(v) for v in ranked.values()),
            "missing or invalid candidate scores")
    # Prefer the actual greedy pick when a rounded score tie is present.
    order = sorted(ranked, key=lambda t: (-ranked[t], t != chosen, t))
    require(order[0] == chosen, "non-greedy result")
    return [[digest(token), ranked[token]] for token in order[:5]]


async def complete(session, url, job, salted):
    body = dict(model="q35", prompt=job["prompt"], max_tokens=16, temperature=0,
                ignore_eos=True, logprobs=5, return_token_ids=True, return_tokens_as_token_ids=True)
    if salted:
        body["cache_salt"] = job["sha256"]
    async with session.post(url + "/v1/completions", json=body) as response:
        response.raise_for_status()
        data = await response.json()
    choice, = data["choices"]
    tokens = choice["token_ids"]
    require(len(tokens) == 16 and data["usage"]["prompt_tokens"] == len(job["prompt"]),
            "wrong response length")
    top = [scores(t, lp) for t, lp in zip(tokens, choice["logprobs"]["top_logprobs"], strict=True)]
    result = dict(record=job["record"], sha256=job["sha256"], prompt_tokens=len(job["prompt"]),
                  request_id=data["id"], tokens=tokens, top=top)
    redact(result)
    return result


async def execute(args):
    import aiohttp

    jobs = inputs(args.directory)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as client:
        with args.out.open("x", encoding="utf-8") as out:
            for phase, rep, policy, number, wave in plan(jobs):
                tmp = args.policy.with_suffix(".tmp")
                tmp.write_text(policy, encoding="utf-8")
                tmp.replace(args.policy)
                async with client.post(args.url + "/reset_prefix_cache") as response:
                    response.raise_for_status()
                requests = await asyncio.gather(*(complete(client, args.url, j, phase != "reload")
                                                  for j in wave))
                row = dict(phase=phase, policy=policy, rep=rep, wave=number, requests=requests)
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(phase, rep, policy, number, len(wave), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--policy", type=Path, default=Path("decode.policy"))
    parser.add_argument("--url", default="http://127.0.0.1:18355")
    parser.add_argument("--out", type=Path, default=Path("decode.jsonl"))
    asyncio.run(execute(parser.parse_args()))
