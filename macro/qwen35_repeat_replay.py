"""Untreated repeats of the sensitive mixed decodes, with and without row capture."""

import argparse
import asyncio
import json
from pathlib import Path

from macro.qwen35_decode_replay import complete
from macro.qwen35_intervention_replay import cases
from macro.qwen35_mixed_replay import inputs
from macro.qwen35_results import require


TARGETS = (4918, 19, 33, 153)


def schedule():
    for rep in range(4):
        for k in TARGETS if rep % 2 == 0 else TARGETS[::-1]:
            for arm in (("trace", "plain", "single") if (rep + TARGETS.index(k)) % 2 == 0
                        else ("single", "plain", "trace")):
                yield f"{rep}.{k}.{arm}", k, arm


async def run(args):
    import aiohttp

    jobs = {job["record"]: (job, peers[0])
            for _, job, peers in cases(inputs(args.directory), args.plan)}
    marker = args.prefix.with_suffix(".record")
    require(not marker.exists(), "existing marker")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=360)) as session:
        with args.prefix.with_suffix(".jsonl").open("x", encoding="utf-8") as out:
            for wave, k, arm in schedule():
                target, peer = jobs[k]
                require(peer["record"] == 132, "wrong peer")
                group = [target] if arm == "single" else [target, peer]
                async with session.post(args.url + "/reset_prefix_cache") as response:
                    response.raise_for_status()
                if arm == "trace":
                    marker.write_text(wave, encoding="utf-8")
                try:
                    requests = await asyncio.gather(*(complete(session, args.url, j, True) for j in group))
                finally:
                    if arm == "trace":
                        marker.unlink()
                print(json.dumps(dict(wave=wave, requests=requests, policy="single"), allow_nan=False),
                      file=out, flush=True)
                print(wave, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, required=True)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--prefix", type=Path, required=True)
    cli.add_argument("--url", default="http://127.0.0.1:18355")
    asyncio.run(run(cli.parse_args()))
