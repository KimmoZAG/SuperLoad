"""Replay record 153 first, with every request forced to local recomputation."""

import argparse
import asyncio
import json
from pathlib import Path

from macro.qwen35_decode_replay import complete
from macro.qwen35_mixed_replay import inputs


# Equal-length alternatives separate prompt identity from scheduled shape.
# Moving #154 changes the order of the long, local prefill within a fixed set.
PEERS = {
    "alone": (),
    "short_a": (132,),
    "short_b": (141,),
    "medium": (140,),
    "short_wave": (132, 130, 134, 135, 155, 158, 159),
    "long_second": (154, 155, 156, 157, 158, 159, 160),
    "long_fourth": (155, 156, 154, 157, 158, 159, 160),
}


def isolation_plan(jobs):
    index = {j["record"]: j for j in jobs}
    for rep in (0, 1):
        for label in (PEERS if rep == 0 else reversed(PEERS)):
            yield rep, label, [index[r] for r in (153, *PEERS[label])]


async def run(args):
    import aiohttp

    jobs = inputs(args.directory)
    if args.prefix.with_suffix(".record").exists():
        raise RuntimeError("do not run while the operator probe is armed")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as client:
        with args.prefix.with_suffix(".peers.jsonl").open("x", encoding="utf-8") as out:
            for rep, label, group in isolation_plan(jobs):
                async with client.post(args.url + "/reset_prefix_cache") as response:
                    response.raise_for_status()
                requests = await asyncio.gather(*(complete(client, args.url, j, True) for j in group))
                print(json.dumps(dict(phase=label, rep=rep, policy="single", requests=requests),
                                 allow_nan=False), file=out, flush=True)
                print(rep, label, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--url", default="http://127.0.0.1:18355")
    parser.add_argument("--prefix", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
