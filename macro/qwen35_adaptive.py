"""Prepare or drive one isolated Qwen3.5 TP2 replay arm."""

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path, PurePosixPath, PureWindowsPath

from macro.qwen35_pressure_replay import inputs
from macro.qwen35_results import require
from macro.qwen35_value import schedule as original, settings
from macro.qwen35_value_results import PROFILE_SHA
from macro.qwen35_write_replay import complete

ARMS = ("guarded", "recent", "async", "pipeline", "feedback")


def options(arm):
    require(arm in ARMS, "unknown replay arm")
    profile = json.loads(Path(__file__).with_name("value.profile.json").read_bytes())
    raw = (json.dumps(profile, indent=2) + "\n").encode()
    require(hashlib.sha256(raw).hexdigest() == PROFILE_SHA, "wrong calibration")
    params = dict(mode="dynamic", io="direct", policy="superload", short_pages=51, chunk_pages=8,
                  buffer_pages=28, first_chunk_pages=2, tail_chunk_pages=28, snapshot_stride=128,
                  write_back=True, verify_load=False, write_min_tokens=4096, write_budget_mib=3072,
                  prefix_reuse=False, host_cache_mib=0, reload_order="benefit",
                  reload_costs=dict(prefill_us_per_token=55, read_mib_s=800, overhead_ms=20, margin_ms=15))
    params.update(settings("early", profile))
    if arm != "guarded":
        params["write_hotspot"] = dict(max_gap=3, min_visits=4, multiplier=4)
    if arm in ("async", "pipeline", "feedback"):
        params["async_write_mib"] = 142
    if arm in ("pipeline", "feedback"):
        params["pipeline_writes"] = True
    if arm == "feedback":
        params["reload_feedback"] = dict(alpha=0.25, ttl_s=30, confirm_pct=10)
    return params


def config(root, arm):
    opts = options(arm)
    opts.update(path=str(root / "trial.store"), stats_path=str(root / "trial"))
    return dict(kv_connector="SuperLoadHybridConnector", kv_role="kv_both", kv_connector_extra_config=opts)


def verify_config(root, arm, *, live=False):
    active = json.loads((root / "trial.active.json").read_bytes())
    saved = json.loads((root / "trial.cfg").read_bytes())
    # A copied Linux config must retain its separators on Windows. Rebuild
    # the expected paths lexically, never open anything from the archive.
    stats = active["stats_path"]
    original = (PurePosixPath(stats) if stats.startswith("/") else PureWindowsPath(stats)).parent
    require(original.is_absolute(), "expected absolute trial directory")
    require((not live or original == root) and saved == config(original, arm)
            and active == saved["kv_connector_extra_config"], "wrong configuration")


def schedule():
    for phase, slot, keys in original():
        if slot == "early" or phase in ("warmup", "control", "control2"):
            yield phase, keys
    # Keep these measurements separate from the original 24 paired waves.
    for key in (148, 150) * 4:
        yield "solo", (key,)


async def run(root, directory, url, arm):
    import aiohttp

    jobs = inputs(directory)
    verify_config(root, arm, live=True)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        with (root / "trial.jsonl").open("x", encoding="utf-8") as out:
            for n, (phase, keys) in enumerate(schedule()):
                async with session.post(url + "/reset_prefix_cache") as response:
                    response.raise_for_status()
                salted = phase in ("warmup", "control", "control2")
                start = time.perf_counter()
                rows = await asyncio.gather(*(complete(session, url, jobs[k], salted) for k in keys))
                elapsed = time.perf_counter() - start
                print(json.dumps(dict(arm=arm, wave=n, phase=phase, requests=rows, elapsed_s=elapsed),
                                 allow_nan=False), file=out, flush=True)
                print(n, phase, keys, round(elapsed, 3), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--arm", required=True, choices=ARMS)
    cmd = cli.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--prepare", action="store_true")
    cmd.add_argument("--directory", type=Path)
    cli.add_argument("--url", default="http://127.0.0.1:18355")
    args = cli.parse_args()
    root = args.root.resolve()
    if args.prepare:
        data = config(root, args.arm)
        root.mkdir()
        (root / "trial.cfg").write_text(json.dumps(data), encoding="utf-8")
    else:
        asyncio.run(run(root, args.directory, args.url, args.arm))
