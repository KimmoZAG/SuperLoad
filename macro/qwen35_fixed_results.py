"""Summarize fixed-buffer repeats without exporting tensor or prompt digests."""

import argparse
import json
import math
import re
from pathlib import Path

from macro.qwen35_cache_results import summarize as inspect_cache
from macro.qwen35_results import read, require


def validate(delta, equal, width):
    bits, values, maximum = delta
    require(type(bits) is type(values) is int and 0 <= values <= bits <= width
            and math.isfinite(maximum) and maximum >= 0 and (bits == 0) == equal
            and (values == 0) == (maximum == 0), "inconsistent BF16 differences")


def reduce_event(event, base):
    require(base["route"] == "fia" and event["qlen"] == [1, 2]
            and all(event[k] == base[k] for k in ("wave", "rank", "layer", "lengths", "query", "cache"))
            and event["live"] == base["outputs"][0], "unmatched FIA call")
    width = event["width"]
    fixed = event["fixed"]
    require(type(width) is int and width > 0 and len(fixed) == 4
            and all(len(pair) == 2 and all(re.fullmatch("[a-f0-9]{64}", d) for d in pair) for pair in fixed)
            and re.fullmatch("[a-f0-9]{64}", event["table"])
            and (event["mask"] is None or re.fullmatch("[a-f0-9]{64}", event["mask"])),
            "invalid fixed inputs or outputs")
    for pair, deltas in zip([event["live"], *fixed[1:]], [event["versus_live"], *event["differences"]], strict=True):
        for a, b, diff in zip(fixed[0], pair, deltas, strict=True):
            validate(diff, a == b, width)
    return dict(wave=event["wave"], rank=event["rank"], layer=event["layer"], width=width,
                ordinary=[len(set(row)) > 1 for row in zip(*base["outputs"], strict=True)],
                versus_live=event["versus_live"], differences=event["differences"])


def metrics(events, row):
    changes = [any(d[row][1] for d in e["differences"]) for e in events]
    items = [d[row] for e in events for d in e["differences"]]
    return dict(events=len(events), changed=sum(changes), changed_pairs=sum(v > 0 for _, v, _ in items),
                changed_values=sum(v for _, v, _ in items),
                compared_values=sum(e["width"] * 3 for e in events),
                max_abs=max(m for _, _, m in items),
                ordinary_changed=sum(e["ordinary"][row] for e in events),
                both_changed=sum(e["ordinary"][row] and c for e, c in zip(events, changes, strict=True)),
                versus_live_changed=sum(e["versus_live"][row][1] > 0 for e in events))


def summarize(prefix):
    cache = inspect_cache(prefix)
    require(not cache["source_cache_mismatch"] and cache["routes"] == {"fia": 240}, "unexpected KV or route")
    events = []
    for rank in range(2):
        base = read(prefix.with_suffix(f".cache{rank}.jsonl"))
        logs = read(prefix.with_suffix(f".fixed{rank}.jsonl"))
        events.extend(reduce_event(f, b) for f, b in zip(logs, base, strict=True))
    return dict(target=metrics(events, 0), peer=metrics(events, 1), events=events)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prefix", type=Path, required=True)
    print(json.dumps(summarize(cli.parse_args().prefix), allow_nan=False, indent=2))
