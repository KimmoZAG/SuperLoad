"""Trigger a short, isolated probe on a fresh and a restored Qwen3.5 prompt."""

import argparse
import asyncio
import json
from pathlib import Path

from macro.qwen35_decode_replay import complete
from macro.qwen35_mixed_replay import inputs

RECORDS = (153, 150)


async def run(args):
    import aiohttp

    jobs = inputs(args.directory)
    marker = args.prefix.with_suffix(".record")
    if marker.exists():
        raise RuntimeError("unexpected probe marker")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as client:
        with args.prefix.with_suffix(".jsonl").open("x", encoding="utf-8") as out:
            # Repeat without observers to check for changed outputs.
            for phase in ("baseline", "probe", "repeat"):
                for record in RECORDS:
                    async with client.post(args.url + "/reset_prefix_cache") as response:
                        response.raise_for_status()
                    if phase == "probe":
                        marker.write_text(str(record), encoding="utf-8")
                    try:
                        row = await complete(client, args.url, jobs[record-129], record == 153)
                    finally:
                        if phase == "probe":
                            marker.unlink()
                    print(json.dumps(dict(phase=phase, request=row)), file=out, flush=True)
                    print(phase, record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--url", default="http://127.0.0.1:18355")
    parser.add_argument("--prefix", required=True, type=Path)
    asyncio.run(run(parser.parse_args()))
