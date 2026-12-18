"""Compare two saved Qwen3.5 TP2 prefixes without exporting tensors.

Run after stopping the two servers. Only the file scanner requires NumPy.
"""

import argparse
import hashlib
import json
import math
import re
from contextlib import ExitStack
from pathlib import Path


def unpack(raw, dtype):
    import numpy as np

    if dtype == "torch.bfloat16":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    return np.frombuffer(raw, {"torch.float32": "<f4", "torch.float16": "<f2"}[dtype])


def scan_rank(stores, key, rank):
    import numpy as np

    rows = []
    checks = [[hashlib.sha256(), hashlib.sha256()] for _ in stores]
    with ExitStack() as stack:
        layouts = []
        files = []
        for store in stores:
            index = json.loads((store / "dynamic-index.json").read_bytes())
            entry, = [e for e in index["entries"] if e["key"] == key]
            path = store / f"dynamic-rank{rank}.json"
            layouts.append((json.loads(path.read_bytes())["layout"]["planes"], entry["tokens"]))
            f = stack.enter_context(path.with_suffix(".bin").open("rb"))
            f.seek(entry["first_page"] * (1 << 20))
            files.append(f)
        if layouts[0] != layouts[1]:
            raise ValueError("prefix lengths or saved layouts do not match")
        planes, tokens = layouts[0]
        for i, (_, name, state, _, dtype, size) in enumerate(planes):
            length = size if state else size // 2048 * tokens
            parts = [f.read(length) for f in files]
            for pair, raw in zip(checks, parts):
                if len(raw) != length:
                    raise ValueError("incomplete snapshot")
                pair[int(state)].update(raw)
            a, b = [unpack(raw, dtype).astype(np.float64) for raw in parts]
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ValueError("non-finite values in saved tensors")
            diff = np.abs(a - b)
            layer = int(re.search(r"layers\.(\d+)", name)[1])
            rows.append(dict(
                rank=rank, layer=layer, tensor=i % 2, kind="GDN" if state else "KV",
                dtype=dtype, count=a.size, changed=int(np.count_nonzero(diff)),
                exact_bytes=parts[0] == parts[1], max_abs=float(np.max(diff)),
                l1=float(np.sum(diff)), sse=float(np.sum(diff**2)),
                norm2_sync=float(np.sum(b**2)),
            ))
    return dict(rows=rows, hashes=[[h.hexdigest() for h in pair] for pair in checks])


def summarize(data, digests):
    """Check the pair against the archived stream hashes, then pool both ranks."""
    groups = {}
    if len(data) != 2:
        raise ValueError("expected TP2")
    expected = {(layer, tensor) for layer in range(40) for tensor in range(2)}
    for rank, item in enumerate(data):
        if item["hashes"] != [digests[name][rank] for name in ("async", "sync")]:
            raise ValueError("unexpected prefix digest")
        seen = set()
        for row in item["rows"]:
            layer = row["layer"]
            key = (layer, row["tensor"])
            if key in seen or row["rank"] != rank or not 0 <= row["changed"] <= row["count"]:
                raise ValueError("invalid rank or plane statistics")
            moments = [row[name] for name in ("sse", "norm2_sync", "l1", "max_abs")]
            if not row["count"] or any(x < 0 or not math.isfinite(x) for x in moments):
                raise ValueError("invalid norm or empty tensor")
            if (row["exact_bytes"] and row["changed"]) or bool(row["sse"]) != bool(row["changed"]):
                raise ValueError("inconsistent change counts")
            seen.add(key)
            groups.setdefault(layer, []).append(row)
        if seen != expected:
            raise ValueError("incomplete layer coverage")
    result = []
    for layer, group in sorted(groups.items()):
        kind, = {row["kind"] for row in group}
        denom = sum(row["norm2_sync"] for row in group)
        sse = sum(row["sse"] for row in group)
        result.append(dict(
            layer=layer, kind=kind, exact=all(row["exact_bytes"] for row in group),
            relative_l2=math.sqrt(sse / denom) if denom else None,
            changed=sum(row["changed"] for row in group), count=sum(row["count"] for row in group),
        ))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("digests", type=Path)
    cli.add_argument("key")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scan", type=Path, help="parent of asyncstore and syncstore")
    mode.add_argument("--stats", type=Path, help="recompute from saved plane statistics")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    digests = json.loads(args.digests.read_bytes())[args.key]
    if args.scan:
        stores = [args.scan / name for name in ("asyncstore", "syncstore")]
        data = [scan_rank(stores, args.key, rank) for rank in range(2)]
    else:
        data = json.loads(args.stats.read_bytes())
    layers = summarize(data, digests)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"), allow_nan=False)
            f.write("\n")
    print(json.dumps(layers, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
