"""Isolate projection shape changes using forced local recomputation on a sealed store."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from macro.qwen35_decode_replay import complete
from macro.qwen35_intervention import MODES
from macro.qwen35_mixed_replay import inputs
from macro.qwen35_results import require

PLAN_SHA = "c5281c7cfd9340ce57139db6028e13948b22b1be0f577bd848ec8ab13830f0b4"
SHAREGPT = (4918, 5622, 19, 5633, 33, 57)


def cases(synthetic, plan):
    jobs = {j["record"]: j for j in synthetic}
    yield "synthetic", jobs[153], [jobs[132], jobs[140]]
    if plan is not None:
        require(hashlib.sha256(plan.read_bytes()).hexdigest() == PLAN_SHA, "wrong ShareGPT plan")
        text = {j["record"]: j for batch in json.loads(plan.read_bytes())[1:] for j in batch}
        for i, record in enumerate(SHAREGPT):
            yield "sharegpt", text[record], [jobs[132 if i % 2 == 0 else 140]]


def waves(synthetic, plan):
    tasks = []
    for source, job, peers in cases(synthetic, plan):
        tasks.append((source, job, None, "control"))
        for peer in peers:
            tasks.extend((source, job, peer, mode) for mode in MODES)
    for rep in (0, 1):
        for source, job, peer, mode in (tasks if rep == 0 else reversed(tasks)):
            wave = f"{rep}.{source}.{job['record']}.{peer['record'] if peer else 0}.{mode}"
            yield wave, rep, mode, [job, peer] if peer else [job]


async def run(args):
    import aiohttp

    marker = args.prefix.with_suffix(".record")
    require(not marker.exists(), "marker already exists")
    jobs = inputs(args.directory)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as client:
        with args.prefix.with_suffix(".jsonl").open("x", encoding="utf-8") as out:
            for wave, rep, mode, group in waves(jobs, args.plan):
                async with client.post(args.url + "/reset_prefix_cache") as response:
                    response.raise_for_status()
                marker.write_text(json.dumps(dict(wave=wave, mode=mode)), encoding="utf-8")
                try:
                    requests = await asyncio.gather(*(complete(client, args.url, j, True) for j in group))
                finally:
                    marker.unlink()
                row = dict(wave=wave, rep=rep, mode=mode, policy="single", requests=requests)
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(wave, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18355")
    asyncio.run(run(parser.parse_args()))
