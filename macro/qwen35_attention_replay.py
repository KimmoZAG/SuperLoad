"""Replay the three ShareGPT targets with the same short peer and no external reads."""

import argparse
import asyncio
import json
from pathlib import Path

from macro.qwen35_decode_replay import complete
from macro.qwen35_intervention_replay import cases
from macro.qwen35_mixed_replay import inputs
from macro.qwen35_results import require


TARGETS = (4918, 19, 33)


def waves():
    for rep in range(4):
        for target in TARGETS if rep % 2 == 0 else TARGETS[::-1]:
            yield f"{rep}.{target}", target


async def run(args):
    import aiohttp

    jobs = {j["record"]: (j, peers[0]) for _, j, peers in cases(inputs(args.directory), args.plan)}
    marker = args.prefix.with_suffix(".record")
    require(not marker.exists(), "stale marker")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as client:
        with args.prefix.with_suffix(".jsonl").open("x", encoding="utf-8") as out:
            for wave, target in waves():
                group = jobs[target]
                require(group[1]["record"] == 132, "wrong peer")
                async with client.post(args.url + "/reset_prefix_cache") as res:
                    res.raise_for_status()
                marker.write_text(wave, encoding="utf-8")
                try:
                    rows = await asyncio.gather(*(complete(client, args.url, j, True) for j in group))
                finally:
                    marker.unlink()
                print(json.dumps(dict(wave=wave, policy="single", requests=rows), allow_nan=False),
                      file=out, flush=True)
                print(wave, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, required=True)
    cli.add_argument("--prefix", type=Path, required=True)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--url", default="http://127.0.0.1:18355")
    asyncio.run(run(cli.parse_args()))
