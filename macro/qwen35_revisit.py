"""Forward reuse opportunities for distinct long Qwen3.5 snapshot boundaries."""

import argparse
import hashlib
import json
from collections import defaultdict
from math import ceil, isfinite
from pathlib import Path

TRACE = "07cedc9ed8aff301994ac68ed4aede8123b7603673575eeba9dd677de663db17"
RESULT = Path(__file__).with_name("diagnostics") / "qwen35-revisit-20261222" / "summary.json"
HORIZONS = (32, 128, 672, 4096)


def describe(group):
    gaps = sorted(item[1] for item in group if item[1] is not None)
    return dict(
        candidates=len(group),
        never=len(group) - len(gaps),
        once=sum(n == 1 for _, _, n in group),
        multiple=sum(n >= 2 for _, _, n in group),
        next_within={str(h): sum(g <= h for g in gaps) for h in HORIZONS},
        median_rows=gaps[ceil(len(gaps) / 2) - 1] if gaps else None,
        p95_rows=gaps[ceil(0.95 * len(gaps)) - 1] if gaps else None,
    )


def profile(rows):
    """A potential write is counted once, at its first terminal boundary occurrence."""
    candidates = {}
    skipped = 0
    for r in rows:
        if (
            type(r["timestamp"]) not in (int, float)
            or not isfinite(r["timestamp"])
            or r["timestamp"] < 0
        ):
            raise ValueError("invalid timestamp")
    for position, row in enumerate(sorted(rows, key=lambda r: r["timestamp"])):
        n, blocks = row["input_length"], row["hash_ids"]
        if (
            type(n) is not int
            or n < 1
            or not isinstance(blocks, list)
            or len(blocks) * 16 < n
            or any(type(b) is not int for b in blocks)
        ):
            raise ValueError("invalid trace row")
        if n + 16 > 12288:
            skipped += 1
            continue
        # A match must leave at least one input token. A longer request may
        # expose several alternative opportunities. Never add them as hits.
        for boundary in range(4096, n, 2048):
            key = tuple(blocks[: boundary // 16])
            if key in candidates:
                entry = candidates[key]
                if entry[1] is None:
                    entry[1] = position - entry[0]
                entry[2] += 1
        target = n // 2048 * 2048
        if target >= 4096:
            candidates.setdefault(tuple(blocks[: target // 16]), [position, None, 0])
    groups = defaultdict(list)
    for key, item in candidates.items():
        groups[str(len(key) * 16)].append(item)
    return dict(
        rows=len(rows),
        skipped=skipped,
        total=describe(list(candidates.values())),
        by_tokens={
            k: describe(v) for k, v in sorted(groups.items(), key=lambda item: int(item[0]))
        },
    )


def rebuild(path):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != TRACE:
        raise ValueError("unexpected Bailian Trace A")
    return dict(sha256=TRACE, **profile([json.loads(line) for line in data.splitlines()]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rebuild(args.trace)
    if args.check and result != json.loads(RESULT.read_bytes()):
        raise ValueError("archived revisit counts differ")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
