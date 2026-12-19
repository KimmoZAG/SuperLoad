"""Compare scheduling policies against one immutable Qwen3.5 TP2 prefix store."""

import argparse
import asyncio
import json
import time
from pathlib import Path

from macro.qwen35_results import require
from macro.qwen35_write_replay import complete


def inputs(directory):
    source = json.loads((directory / "dynamic-plan.json").read_bytes())
    jobs = [j for j in source if not j["warmup"]]
    jobs.extend(json.loads((directory / "hold4.json").read_bytes()))
    require([j["record"] for j in jobs] == list(range(129, 193)), "incorrect input order")
    return jobs


def serial_plan(jobs):
    yield "warmup", 0, jobs[:1], True
    subset = [j for j in jobs if j["record"] == 143 or
              (len(j["prompt"]) if "prompt" in j else j["prompt_tokens"]) >= 4096]
    for phase in ("control", "populate", "reload", "control2"):
        for i, job in enumerate(subset):
            yield phase, i, [job], phase.startswith("control")


async def wave(session, url, group, salted):
    async with session.post(url + "/reset_prefix_cache") as response:
        response.raise_for_status()
    start = time.perf_counter()
    batch = await asyncio.gather(*(complete(session, url, j, flag)
                                   for j, flag in zip(group, salted)))
    return dict(elapsed_s=time.perf_counter() - start, requests=batch)


async def seed(args):
    import aiohttp

    jobs = inputs(args.directory)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        with args.out.open("x", encoding="utf-8") as out:
            for phase, index, group, salted in serial_plan(jobs):
                row = await wave(session, args.url, group, [salted] * len(group))
                print(json.dumps(dict(phase=phase, wave=index, **row)), file=out, flush=True)
                print(phase, group[0]["record"], round(row["elapsed_s"], 3), flush=True)


ARMS = ("shared", "intact", "by_state", "single")


def plan(jobs):
    yield "warmup", 0, "shared", 0, jobs[:8], [True] * 8
    for rep in range(2):
        phases = ("control", "reload") if not rep else ("reload", "control")
        for phase in phases:
            for number in range(8):
                # Rotate the lead policy and reverse the order in pass two.
                i = number if not rep else 7 - number
                arms = ARMS[i % 4:] + ARMS[:i % 4]
                for arm in (arms[::-1] if rep else arms):
                    yield phase, rep, arm, i, jobs[i*8:i*8+8], [phase == "control"] * 8
    # Hold the eight client inputs fixed. Allow only #150 to use the
    # external store, so #148 cannot consume the reload budget first.
    group = jobs[16:24]
    for rep in range(2):
        for arm in (ARMS[::-1] if rep else ARMS):
            yield "probe", rep, arm, 2, group, [j["record"] != 150 for j in group]


def confirmation(jobs):
    """Counterbalance shared and by_source under the same all-local control."""
    yield "warmup", 0, "shared", 0, jobs[:8], [True] * 8
    for rep in range(2):
        for i in (range(8) if not rep else reversed(range(8))):
            arms = ("shared", "by_source")
            if (i + rep) % 2:
                arms = arms[::-1]
            phases = [("control", "shared")] + [("reload", arm) for arm in arms]
            if rep:
                phases = phases[1:] + phases[:1]
            for phase, arm in phases:
                yield phase, rep, arm, i, jobs[i*8:i*8+8], [phase == "control"] * 8
    group = jobs[16:24]
    for rep in range(2):
        arms = ("shared", "by_source")
        for arm in (arms[::-1] if rep else arms):
            yield "probe", rep, arm, 2, group, [j["record"] != 150 for j in group]


async def mixed(args):
    import aiohttp

    jobs = inputs(args.directory)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        with args.out.open("x", encoding="utf-8") as out:
            schedule = confirmation if args.confirm else plan
            for phase, rep, arm, index, group, salted in schedule(jobs):
                tmp = args.policy.with_suffix(".tmp")
                tmp.write_text(arm, encoding="utf-8")
                tmp.replace(args.policy)
                row = await wave(session, args.url, group, salted)
                print(json.dumps(dict(phase=phase, rep=rep, policy=arm, wave=index, **row)),
                      file=out, flush=True)
                print(phase, rep, arm, index, round(row["elapsed_s"], 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18355")
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--confirm", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", action="store_true")
    mode.add_argument("--policy", type=Path)
    args = parser.parse_args()
    if args.confirm and args.seed:
        parser.error("--confirm requires --policy")
    asyncio.run(seed(args) if args.seed else mixed(args))
