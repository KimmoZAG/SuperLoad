"""Hold the first request fixed and toggle external access on the read-side outlier."""

import argparse
import asyncio
import json
from pathlib import Path

from macro.qwen35_decode_replay import complete
from macro.qwen35_mixed_replay import inputs


def target_plan(jobs):
    by_id = {job["record"]: job for job in jobs}
    arms = [(peer, phase) for peer in (None, 138, 140, 144) for phase in ("control", "reload")]
    for rep in (0, 1):
        for peer, phase in (arms if rep == 0 else reversed(arms)):
            group = [by_id[137]]
            if peer:
                group.append(by_id[peer])
            yield phase, rep, "single", peer, group


async def run(args):
    import aiohttp

    jobs = inputs(args.directory)
    if args.prefix.with_suffix(".record").exists():
        raise RuntimeError("probe marker still armed")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as client:
        with args.prefix.with_suffix(".target.jsonl").open("x", encoding="utf-8") as out:
            for phase, rep, policy, peer, group in target_plan(jobs):
                async with client.post(args.url + "/reset_prefix_cache") as response:
                    response.raise_for_status()
                requests = await asyncio.gather(*(
                    complete(client, args.url, j, phase == "control" or j["record"] != 137)
                    for j in group))
                print(json.dumps(dict(phase=phase, rep=rep, policy=policy, wave=peer, requests=requests),
                                 allow_nan=False), file=out, flush=True)
                print(rep, phase, peer, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--url", default="http://127.0.0.1:18355")
    parser.add_argument("--prefix", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
