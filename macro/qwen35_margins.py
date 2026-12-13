"""Probe greedy top-two margins in the two batches with first-token disagreements."""
import argparse
import asyncio
import hashlib
import json
import math
import struct
from pathlib import Path


def digest(token):
    return hashlib.sha256(struct.pack("<I", token)).hexdigest()


def top_two(choice):
    top = choice["logprobs"]["top_logprobs"][0]
    scores = {int(key.removeprefix("token_id:")): float(value) for key, value in top.items()}
    chosen, = choice["token_ids"]
    other = max((t for t in scores if t != chosen), key=scores.get)
    gap = scores[chosen] - scores[other]
    if gap < 0 or not math.isfinite(gap):
        raise ValueError("expected finite top scores and greedy decoding")
    return dict(first_sha256=digest(chosen), second_sha256=digest(other),
                top_logprob=scores[chosen], runner_up_logprob=scores[other], gap=gap)


def compare(probes, measurements):
    """Verify paired probes, including the byte checks on both restoring ranks."""
    from macro.qwen35_sweep import audit_job, index_workers, require

    workers = index_workers(probes["workers"])
    clients = probes["clients"]
    expected = [(size, salted) for size in (1, 4, 8) for salted in (True, False)]
    require([(row["concurrency"], row["full_prefill"]) for row in clients] == expected,
            "wrong probe protocol")
    plan = measurements["base"]["clients"]["c4"]
    long_wave, short_wave = [row["requests"] for row in plan[3:5]]
    target = [j for j in short_wave if j["record"] in (5624, 31)]
    by_size = {1: target, 4: short_wave, 8: long_wave + short_wave}
    restored = {}
    reference = {}
    for batch in clients:
        size = batch["concurrency"]
        salted = batch["full_prefill"]
        for j, prompt in zip(batch["requests"], by_size[size], strict=True):
            require(j["record"] == prompt["record"] and j["sha256"] == prompt["sha256"],
                    "changed probe prompt")
            require(j["gap"] == j["top_logprob"] - j["runner_up_logprob"]
                    and 0 <= j["gap"] < math.inf and j["first_sha256"] != j["second_sha256"],
                    "wrong probe scores")
            if not salted:
                audit_job(dict(j, blocks=prompt["blocks"]), "audit", "r8", workers)
            (reference if salted else restored)[size, j["record"]] = j
    require(not any(workers), "orphan probe event")
    rows = []
    for j in target:
        record = j["record"]
        for size in by_size:
            a, b = reference[size, record], restored[size, record]
            rows.append(dict(record=record, concurrency=size,
                             prefill_gap=a["gap"], restore_gap=b["gap"],
                             same_first=a["first_sha256"] == b["first_sha256"],
                             same_top_two={a["first_sha256"], a["second_sha256"]} ==
                             {b["first_sha256"], b["second_sha256"]},
                             prefill_matches_serial=a["first_sha256"] == reference[1, record]["first_sha256"],
                             restore_matches_serial=b["first_sha256"] == restored[1, record]["first_sha256"]))
    return rows


async def run(args):
    import aiohttp

    plan = json.loads(args.plan.read_bytes())
    wave = plan[3] + plan[4]
    targets = [j for j in wave if j["record"] in (5624, 31)]
    if len(targets) != 2:
        raise ValueError("expected the archived Qwen3.5 window plan")

    async def one(job, salted):
        body = dict(model="q35", prompt=job["prompt"], max_tokens=1, temperature=0,
                    ignore_eos=True, logprobs=5, return_token_ids=True, return_tokens_as_token_ids=True)
        if salted:
            body["cache_salt"] = job["sha256"]
        async with session.post(args.url + "/v1/completions", json=body) as response:
            response.raise_for_status()
            result = await response.json()
        return dict(record=job["record"], sha256=job["sha256"], request_id=result["id"],
                    **top_two(result["choices"][0]))

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        with args.out.open("x", encoding="utf-8") as f:
            for size, jobs in [(1, targets), (4, plan[4]), (8, wave)]:
                for salted in (True, False):
                    async with session.post(args.url + "/reset_prefix_cache") as response:
                        response.raise_for_status()
                    if size == 1:
                        rows = [await one(job, salted) for job in jobs]
                    else:
                        rows = await asyncio.gather(*(one(job, salted) for job in jobs))
                    print(json.dumps(dict(concurrency=size, full_prefill=salted, requests=rows)),
                          file=f, flush=True)
                    print(size, salted, [(j["record"], round(j["gap"], 5))
                                         for j in rows if j["record"] in (5624, 31)], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("plan.json"))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--audit", type=Path, help="folder with probes.json and measurements.json")
    parser.add_argument("--url", default="http://127.0.0.1:18355")
    args = parser.parse_args()
    if args.audit:
        print(json.dumps(compare(json.loads((args.audit / "probes.json").read_bytes()),
                                 json.loads((args.audit / "measurements.json").read_bytes())), indent=2))
    else:
        asyncio.run(run(args))
