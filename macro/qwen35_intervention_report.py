"""Aggregate audited intervention outcomes without distributing token-level scores."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from macro.qwen35_intervention import MODES
from macro.qwen35_intervention_results import expected_waves, summarize
from macro.qwen35_results import read, require


def order_comparisons(rows, *, include_text):
    """Compare each target against its own repeat, including the isolated runs."""
    pairs = defaultdict(list)
    for row, (wave, *_rest) in zip(rows, expected_waves(include_text), strict=True):
        require(row["wave"] == wave, "incorrect repeat order")
        pairs[wave.split(".", 1)[1]].append(row["requests"][0])
    return {key: dict(same_output=a["output_sha256"] == b["output_sha256"],
                      same_first_decode_scores=a["top"][1] == b["top"][1])
            for key, (a, b) in pairs.items()}


def report(events, *, include_text):
    """Count recoveries and regressions against the same mixed control."""
    groups = defaultdict(list)
    controls = {}
    specs = [row for row in expected_waves(include_text) if row[3]]
    require(len(events) == len(specs), "missing comparisons")
    for e, (wave, _, _, _, mode) in zip(events, specs):
        require(e["wave"] == wave, "incorrect comparison order")
        key = wave.rsplit(".", 1)[0]
        require(controls.setdefault(key, e["control_split"]) == e["control_split"],
                "inconsistent control split")
        flags = ("output_matches_control", "first_decode_scores_restored", "first_decode_scores_changed")
        require(all(type(e[flag]) is bool for flag in flags), "invalid comparison flag")
        require(all(v is None or type(v) is int and 1 <= v <= 16
                    for v in (e["split"], e["control_split"])), "invalid split position")
        columns = {f"tp{rank}.{stage}" for rank in (0, 1)
                   for stage in ("qkvz", "expert") if mode in (stage, "both")}
        require(set(e["changed"]) == columns and all(type(n) is int and n >= 0 for n in e["changed"].values()),
                "unexpected intervention counts")
        if mode == "control":
            require(e["split"] == e["control_split"] and e["output_matches_control"]
                    and not e["first_decode_scores_changed"],
                    "mixed control not self-consistent")
        if e["output_matches_control"]:
            require(e["split"] == e["control_split"], "same output with different split")
        else:
            require(e["split"] is not None or e["control_split"] is not None,
                    "different outputs both match reference")
        groups[wave.split(".")[1], mode].append(e)

    table = {}
    for source in (("synthetic", "sharegpt") if include_text else ("synthetic",)):
        for mode in MODES:
            block = groups[source, mode]
            table[f"{source}/{mode}"] = dict(
                waves=len(block),
                control_matches=sum(e["control_split"] is None for e in block),
                matches=sum(e["split"] is None for e in block),
                regained=sum(e["control_split"] is not None and e["split"] is None for e in block),
                lost=sum(e["control_split"] is None and e["split"] is not None for e in block),
                changed_vs_control=sum(not e["output_matches_control"] for e in block),
                changed_without_projection_delta=sum(not e["output_matches_control"]
                                                     and not any(e["changed"].values()) for e in block),
                changed_first_decode_scores=sum(e["first_decode_scores_changed"] for e in block),
                exact_first_decode_scores=sum(e["first_decode_scores_restored"] for e in block),
                regained_first_decode_scores=sum(e["first_decode_scores_restored"]
                                                 and e["first_decode_scores_changed"] for e in block),
                changed_projection=sum(any(e["changed"].values()) for e in block),
            )
    return table


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prefix", type=Path, required=True)
    cli.add_argument("--include-text", action="store_true")
    opts = cli.parse_args()
    events = summarize(opts.prefix, opts.include_text)
    repeats = order_comparisons(read(opts.prefix.with_suffix(".jsonl")), include_text=opts.include_text)
    print(json.dumps(dict(summary=report(events, include_text=opts.include_text),
                          repeats=repeats, mixed=events), indent=2))
