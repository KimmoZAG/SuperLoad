"""Replay the four single-peer controls with forward observations on both ranks."""

import argparse
import asyncio
import json
from pathlib import Path

from macro.qwen35_decode_isolation import isolation_plan
from macro.qwen35_decode_replay import complete
from macro.qwen35_mixed_replay import inputs


def path_plan(jobs):
    for rep, label, group in isolation_plan(jobs):
        if len(group) <= 2:
            yield rep, label, group


async def run(args):
    import aiohttp

    jobs = inputs(args.directory)
    marker = args.prefix.with_suffix(".record")
    if marker.exists():
        raise RuntimeError("unexpected probe marker")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as client:
        with args.prefix.with_suffix(".jsonl").open("x", encoding="utf-8") as out:
            for rep, label, group in path_plan(jobs):
                async with client.post(args.url + "/reset_prefix_cache") as response:
                    response.raise_for_status()
                marker.write_text(f"{rep}.{label}", encoding="utf-8")
                try:
                    requests = await asyncio.gather(*(complete(client, args.url, j, True) for j in group))
                finally:
                    marker.unlink()
                print(json.dumps(dict(phase=label, rep=rep, policy="single", requests=requests),
                                 allow_nan=False), file=out, flush=True)
                print(rep, label, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--url", default="http://127.0.0.1:18355")
    parser.add_argument("--prefix", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
