"""Validate both TP ranks, operator controls and all-local peer interventions."""

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

from macro.qwen35_decode_isolation import PEERS
from macro.qwen35_decode_results import audit, compare, export
from macro.qwen35_results import read, require

LAYERS = (0, 1, 38)
CASES = {(1, 0), (2, 0), (2, 1), (4, 0), (4, 3), (8, 0), (8, 7)}
ROWS = CASES | {(128, 0), (128, 127), (1024, 0), (1024, 1023)}


def check_metric(row):
    require(row["count"] > 0 and 0 <= row["changed"] <= row["count"]
            and all(math.isfinite(row[k]) and row[k] >= 0 for k in ("max_abs", "sse", "norm_sq")),
            "invalid operator comparison")
    same = row["reference"] == row["actual"]
    require(len(row["reference"]) == len(row["actual"]) == 64
            and (not same or row["changed"] == 0)
            and (row["changed"] == 0) == (row["max_abs"] == row["sse"] == 0),
            "inconsistent digest or error")
    return same


def operator_results(workers):
    require(len(workers) == 2, "two ranks required")
    expected = None
    totals = defaultdict(list)
    for rank, events in enumerate(workers):
        groups = defaultdict(set)
        reference = {}
        for e in events:
            record, layer, stage = e["record"], e["layer"], e["stage"]
            key = (record, layer, stage)
            case = e["width"], e["position"]
            require(e["rank"] == rank and layer in LAYERS and record in (150, 153)
                    and case not in groups[key], "bad rank, case or target")
            groups[key].add(case)
            kernel = stage in ("prefill", "decode")
            if kernel:
                tokens = 1 if stage == "decode" else (782 if record == 150 else 112)
                require(e["tokens"] == tokens, "unexpected length")
            for field in (("output", "state") if kernel else ("output",)):
                values = e[field]
                ref = (values["reference"], values["dtype"], values["count"], values["norm_sq"])
                require(reference.setdefault((key, field), ref) == ref, "changed reference")
                same = check_metric(values)
                kind = "control" if case[0] == 1 else "small" if case[0] <= 8 else "large"
                totals[stage, field, kind].append((same, values))
        stages = {stage for _, _, stage in groups}
        require(stages in ({"prefill", "decode", "in_proj_ba", "in_proj_qkvz"},
                           {"prefill", "decode", "in_proj_ba", "in_proj_qkv"}), "missing stage")
        require(expected is None or expected == stages, "rank disagreement")
        expected = stages
        for record in (150, 153):
            for layer in LAYERS:
                for stage in stages:
                    cases = ROWS if stage.startswith("in_proj_") else CASES
                    require(groups[record, layer, stage] == cases, "incomplete operator grid")
    results = {}
    for (stage, field, kind), pairs in sorted(totals.items()):
        values = [v for _, v in pairs]
        norm = sum(v["norm_sq"] for v in values)
        results.setdefault(stage + "." + field, {})[kind] = dict(
            n=len(values), exact=sum(ok for ok, _ in pairs), changed=sum(v["changed"] for v in values),
            max_abs=max(v["max_abs"] for v in values),
            relative_l2=math.sqrt(sum(v["sse"] for v in values) / norm) if norm else None)
    return results


def peer_results(rows, traces):
    items = {(r["phase"], r.get("rep"), j["record"]): j for r in rows for j in r["requests"]}
    controls = {}
    for target in (153, 150):
        base = items["baseline", None, target]
        controls[str(target)] = {phase: compare(base, items[phase, None, target], traces)
                                 for phase in ("probe", "repeat")}
    details = {}
    for label, peers in PEERS.items():
        group = []
        for rep in (0, 1):
            target = items[label, rep, 153]
            trace = traces[target["request_id"]]
            require(trace[0][1] == ((153, 0, 112),), "target did not prefill alone")
            arrivals = []
            for _, batch, _ in trace:
                arrivals.extend(record for record, offset, _ in batch if offset == 0)
            require(arrivals == [153, *peers], "peer order drift")
            group.append(dict(first_difference=compare(items["alone", rep, 153], target, traces),
                              trajectory=[[len(batch), sum(n for _, _, n in batch)] for _, batch, _ in trace]))
        details[label] = dict(passes=group, repeat=compare(items[label, 0, 153], items[label, 1, 153], traces))
    equal_shape = [compare(items["short_a", r, 153], items["short_b", r, 153], traces) for r in (0, 1)]
    for rep in (0, 1):
        require(details["short_a"]["passes"][rep]["trajectory"] ==
                details["short_b"]["passes"][rep]["trajectory"], "unequal shape controls")
    return dict(observer_controls=controls, peers=details, equal_shape=equal_shape)


def summary(data):
    hits, traces = audit(data, probe=True)
    require(len(hits) == 3, "unexpected access")
    return dict(operators=operator_results(data["operators"]), **peer_results(data["rows"], traces))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--prefix", default="probe")
    args = parser.parse_args()
    if args.export:
        root = args.export
        data = export(root, args.prefix, json.loads((root / "frozen.json").read_bytes()))
        data["operators"] = [read(root / f"{args.prefix}.probe{i}.jsonl") for i in (0, 1)]
    else:
        data = json.loads(gzip.decompress(args.archive.read_bytes()))
    report = summary(data)
    if args.export:
        args.archive.write_bytes(gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0))
    print(json.dumps(report, indent=2))
