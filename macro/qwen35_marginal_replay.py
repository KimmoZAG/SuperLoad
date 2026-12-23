"""Balanced forced reload vs salted recompute on an immutable Qwen3.5 store."""

import argparse
import asyncio
import json
from pathlib import Path

from macro.qwen35_pressure import LONG
from macro.qwen35_pressure_replay import inputs
from macro.qwen35_write_replay import complete


def schedule():
    yield -1, "warm", LONG[0]
    yield -1, "prime", LONG[1]
    for rep in range(4):
        records = LONG if rep % 2 == 0 else LONG[::-1]
        for i in (0, 4, 2, 6, 1, 5, 3, 7):
            k = records[(i + 2 * (rep // 2)) % len(records)]
            order = ("full", "load")
            if (LONG.index(k) + rep) % 2:
                order = order[::-1]
            for arm in order:
                yield rep, arm, k


async def run(args):
    import aiohttp

    jobs = inputs(args.directory)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as session:
        with args.out.open("x", encoding="utf-8") as out:
            for rep, arm, k in schedule():
                async with session.post(args.url + "/reset_prefix_cache") as response:
                    response.raise_for_status()
                row = await complete(session, args.url, jobs[k], arm in ("warm", "full"))
                print(json.dumps(dict(rep=rep, arm=arm, **row), allow_nan=False), file=out, flush=True)
                print(rep, arm, k, round(row["ttft_ms"], 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--url", default="http://127.0.0.1:18355")
    asyncio.run(run(cli.parse_args()))
