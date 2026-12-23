"""Compare live and repeated eager attention outputs against dense CPU FP32."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from macro.qwen35_cache_results import summarize as inspect_cache
from macro.qwen35_results import read, require


def reduce_event(base, event):
    require(base["route"] == "fia" and len(event["errors"]) == 2 and all(
        event[k] == base[k] for k in ("wave", "rank", "layer", "lengths", "query", "cache", "outputs")),
        "wrong reference inputs or outputs")
    for row, outputs in zip(event["errors"], zip(*base["outputs"], strict=True), strict=True):
        require(len(row["maximum"]) == len(row["squared"]) == len(outputs) == 3, "wrong repeat count")
        seen = {}
        for key, peaks, squares in zip(outputs, row["maximum"], row["squared"], strict=True):
            require(len(peaks) == len(squares) == 8, "wrong number of local heads")
            require(seen.setdefault(key, (peaks, squares)) == (peaks, squares), "inconsistent reference")
            for p, s in zip(peaks, squares, strict=True):
                require(math.isfinite(p) and math.isfinite(s) and p >= 0
                        and p*p*(1-1e-5) <= s <= 256*p*p*(1+1e-5), "invalid head error")
    return dict(wave=base["wave"], layer=base["layer"], rank=base["rank"], errors=event["errors"],
                changed=[len(set(group)) > 1 for group in zip(*base["outputs"], strict=True)])


def stats(events, row, call):
    maxima = [e["errors"][row]["maximum"][call] for e in events]
    squares = [v for e in events for v in e["errors"][row]["squared"][call]]
    return dict(rows=len(events), max_abs=max(map(max, maxima)), median_row_max=median(map(max, maxima)),
                rmse=math.sqrt(math.fsum(squares) / (256*len(squares))),
                rows_above_01=sum(max(m) > 0.1 for m in maxima),
                heads_above_01=sum(p > 0.1 for m in maxima for p in m),
                stable_rows_above_01=sum(max(m) > 0.1 and not e["changed"][row]
                                         for e, m in zip(events, maxima, strict=True)))


def summary(events):
    return {name: dict(changed=sum(e["changed"][row] for e in events),
                       calls=[stats(events, row, t) for t in range(3)])
            for row, name in enumerate(("target", "peer"))}


def analyze(prefix):
    cache = inspect_cache(prefix)
    require(not cache["source_cache_mismatch"] and cache["routes"] == {"fia": 240}, "wrong KV or route")
    events = []
    for rank in range(2):
        base = read(prefix.with_suffix(f".cache{rank}.jsonl"))
        refs = read(prefix.with_suffix(f".reference{rank}.jsonl"))
        events.extend(reduce_event(b, e) for b, e in zip(base, refs, strict=True))
    return summary(events), events


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    report, _ = analyze(parser.parse_args().prefix)
    print(json.dumps(report, indent=2, allow_nan=False))
