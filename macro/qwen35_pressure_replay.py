"""Fixed pressure replay on the eight long prompts in Bailian records 129..192."""

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path

from macro.qwen35_write_replay import complete
from macro.qwen35_results import require
from macro.qwen35_pressure import LONG, schedule


INPUTS = {
    "dynamic-plan.json": "7389c9a828c3400089b729e5da58c8eb8e597517536b7b37d805271829357fc9",
    "hold4.json": "ae2939aff3ff7e7856f17d4da580cbee48443f9a1f887c046cdeae58e7f51019",
}


def inputs(directory):
    jobs = {}
    for name, digest in INPUTS.items():
        raw = (directory / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, "unexpected replay plan")
        for j in json.loads(raw):
            if not j.get("warmup") and len(j["prompt"]) >= 4096:
                jobs[j["record"]] = j
    require(tuple(jobs) == LONG, "unexpected long prompts")
    return jobs


def probe():
    yield "warmup", "probe", (137,)
    for record in LONG:
        yield "control", "probe", (record,)
        yield "cold", "probe", (record,)
        yield "repeat", "probe", (record,)
    for record in (148, 137, 192, 154):
        yield "return", "probe", (record,)
        yield "again", "probe", (record,)


async def run(args):
    import aiohttp

    jobs = inputs(args.directory)
    waves = probe() if args.probe else schedule()
    if args.value:
        from macro.qwen35_value import schedule as value_schedule
        waves = value_schedule()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        with args.out.open("x", encoding="utf-8") as out:
            for i, (phase, arm, keys) in enumerate(waves):
                if not args.probe:
                    args.selector.write_text(arm, encoding="utf-8")
                async with session.post(args.url + "/reset_prefix_cache") as r:
                    r.raise_for_status()
                salted = phase.startswith("control") or phase == "warmup"
                start = time.perf_counter()
                rows = await asyncio.gather(*(complete(session, args.url, jobs[k], salted) for k in keys))
                elapsed = time.perf_counter() - start
                print(json.dumps(dict(phase=phase, arm=arm, wave=i, requests=rows, elapsed_s=elapsed)),
                      file=out, flush=True)
                print(i, phase, arm, keys, round(elapsed, 3), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, required=True)
    cli.add_argument("--url", default="http://127.0.0.1:18355")
    cli.add_argument("--out", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--value", action="store_true")
    cli.add_argument("--selector", type=Path, default=Path("pairs.arm"))
    asyncio.run(run(cli.parse_args()))
