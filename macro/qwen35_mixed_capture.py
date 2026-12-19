"""Measure TP2 GDN deviations on cold writes relative to an isolated serial seed."""

import argparse
import asyncio
import json
from pathlib import Path

from macro.qwen35_dynamic_results import check_index
from macro.qwen35_mixed_replay import inputs, wave
from macro.qwen35_results import require
from macro.qwen35_write_digests import hashes
from superload.integrations.dynamic import BLOCK
from superload.integrations.hybrid import PAGE


async def capture(args):
    import aiohttp

    jobs = inputs(args.directory)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        with args.out.open("x", encoding="utf-8") as out:
            for number in range(-1, 8):
                i = max(number, 0) * 8
                row = await wave(session, args.url, jobs[i:i+8], [number < 0] * 8)
                print(json.dumps(dict(wave=number, **row)), file=out, flush=True)
                print(number, round(row["elapsed_s"], 3), flush=True)


def states(folder, entry, rank):
    import numpy as np

    path = folder / f"dynamic-rank{rank}.json"
    planes = json.loads(path.read_bytes())["layout"]["planes"]
    with path.with_suffix(".bin").open("rb") as source:
        source.seek(entry["first_page"] * PAGE)
        for _, name, state, _, dtype, size in planes:
            if not state:
                source.seek(size // BLOCK * entry["tokens"], 1)
                continue
            layer = int(name.split(".layers.")[1].split(".")[0])
            data = source.read(size)
            require(len(data) == size, "short state")
            if dtype == "torch.float32":
                values = np.frombuffer(data, dtype="<f4")
            elif dtype == "torch.bfloat16":
                values = (np.frombuffer(data, dtype="<u2").astype("<u4") << 16).view("<f4")
            else:
                raise ValueError("unexpected state dtype")
            yield layer, dtype, values.astype("float64")


def distance(left, right):
    import numpy as np

    result = []
    for (layer, dtype, a), (other, kind, b) in zip(left, right, strict=True):
        require((layer, dtype, a.shape) == (other, kind, b.shape), "layout mismatch")
        require(np.isfinite(a).all() and np.isfinite(b).all(), "non-finite state")
        diff = a - b
        result.append(dict(layer=layer, dtype=dtype, count=int(a.size),
                           changed=int(np.count_nonzero(diff)), max_abs=float(abs(diff).max()),
                           sse=float((diff ** 2).sum()), reference_sq=float((a ** 2).sum())))
    return result


def measure(root):
    result = {}
    ref = root / "store"
    manifest = json.loads((ref / "dynamic-index.json").read_bytes())
    check_index(manifest, 128)
    originals = {e["key"]: e for e in manifest["entries"]}
    for arm in ("shared", "single"):
        folder = root / (arm + "store")
        index = json.loads((folder / "dynamic-index.json").read_bytes())
        check_index(index, 128)
        require(index["header"] == manifest["header"], "different model or layout")
        result[arm] = {}
        for e in index["entries"]:
            key = e["key"]
            base = originals[key]
            require(e["tokens"] == base["tokens"], "different prefix lengths")
            result[arm][key] = [
                dict(hashes=hashes(folder, e, rank),
                     planes=distance(states(ref, base, rank), states(folder, e, rank)))
                for rank in (0, 1)]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18355")
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    if args.measure:
        data = measure(args.directory)
        with args.out.open("x", encoding="utf-8") as out:
            print(json.dumps(data, allow_nan=False), file=out)
    else:
        asyncio.run(capture(args))
