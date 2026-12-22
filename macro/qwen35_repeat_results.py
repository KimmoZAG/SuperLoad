"""Align two-rank MoE observations with common token histories before comparing repeats."""

import argparse
import json
import re
from itertools import combinations
from pathlib import Path

from macro.qwen35_decode_results import schedule as align, validate_scores
from macro.qwen35_repeat_replay import TARGETS, schedule
from macro.qwen35_results import read, require

STAGES = ("input", "ids", "set", "weights", "partial", "reduced")
FIELDS = {f"{layer}.{stage}" for layer in range(40) for stage in STAGES}


def compare(a, b):
    scores = list(zip(a["top"], b["top"], strict=True))
    split = next((i for i, (x, y) in enumerate(scores, 1) if x[0][0] != y[0][0]), None)
    require((split is None) == (a["output_sha256"] == b["output_sha256"]), "output disagreement")
    changed = next((i for i, (x, y) in enumerate(scores, 1) if x != y), None)
    return dict(split=split, scores=changed)


def differences(left, right, split):
    """At the split itself the input histories are still identical."""
    earliest = {}
    for token in range(2, (split or 16) + 1):
        for layer in range(40):
            for stage in STAGES:
                if stage in earliest:
                    continue
                key = f"{layer}.{stage}"
                ranks = [rank for rank in (0, 1)
                         if left[token][rank][key] != right[token][rank][key]]
                if ranks:
                    earliest[stage] = [token, layer, ranks]
    return earliest


def audit(rows, steps, ranks):
    require(len(ranks) == 2, "expected both ranks")
    jobs, ids, inputs = {}, set(), {}
    for row, (wave, record, arm) in zip(rows, schedule(), strict=True):
        group = row["requests"]
        require(row["wave"] == wave and row["policy"] == "single" and
                [j["record"] for j in group] == ([record] if arm == "single" else [record, 132]),
                "wrong replay schedule")
        for j in group:
            validate_scores(j)
            identity = j["prompt_tokens"], j["sha256"]
            require(j["request_id"] not in ids and inputs.setdefault(j["record"], identity) == identity,
                    "duplicate request or changed input")
            ids.add(j["request_id"])
        jobs[wave] = group[0]
    traces = align(rows, steps, {})
    actual = {s["step"]: s["spans"] for s in steps}
    logs = [iter(v) for v in ranks]
    captured, reference = {}, {}
    for wave, record, arm in schedule():
        trace = traces[jobs[wave]["request_id"]]
        spans = [batch for _, batch, _ in trace]
        require(reference.setdefault((record, arm == "single"), spans) == spans, "different schedule")
        mixed = [step for step, batch, p in trace if p and len(batch) > p]
        if arm == "single":
            require(all(len(batch) == 1 for batch in spans), "not isolated")
            continue
        require(mixed == [trace[-15][0]] and spans[-15] == (
            (record, inputs[record][0], 1), (132, 0, 70)), "unexpected mixed decode")
        if arm != "trace":
            continue
        captured[wave] = {}
        for index, (step, batch, _) in enumerate(trace[1:], 2):
            pair = []
            for rank, log in enumerate(logs):
                e = next(log, None)
                require(e and (e["rank"], e["wave"], e["token"]) == (rank, wave, index)
                        and e["requests"] == [s[0] for s in actual[step]]
                        and e["rows"] == sum(count for _, _, count in batch), "misaligned trace")
                stages = e["stages"]
                require(stages.keys() == FIELDS and all(re.fullmatch("[0-9a-f]{64}", d)
                                                       for d in stages.values()), "bad layer coverage")
                pair.append(stages)
            # Skip any remaining chunk of prompt processing, even if only one row.
            token = index - len(trace) + 16
            if token >= 2:
                require(batch[0] == (record, inputs[record][0] + token - 2, 1), "wrong target")
                captured[wave][token] = pair
    require(all(next(log, None) is None for log in logs), "extra events")

    report = {}
    for k in TARGETS:
        repeated = {}
        for arm in ("single", "plain", "trace"):
            repeated[arm] = []
            for i, j in combinations(range(4), 2):
                a, b = f"{i}.{k}.{arm}", f"{j}.{k}.{arm}"
                diff = compare(jobs[a], jobs[b])
                if arm == "trace":
                    diff["first"] = differences(captured[a], captured[b], diff["split"])
                repeated[arm].append(dict(reps=[i, j], **diff))
        controls = []
        for i in range(4):
            alone, plain, trace = (jobs[f"{i}.{k}.{s}"] for s in ("single", "plain", "trace"))
            controls.append(dict(plain_single=compare(plain, alone), trace_plain=compare(trace, plain)))
        report[str(k)] = dict(repeated=repeated, controls=controls)
    return report


def summarize(prefix):
    def load(key):
        return read(prefix.with_suffix(key + ".jsonl"))
    for suffix in (".rank0", ".rank1", ".decisions"):
        require(not load(suffix), "external activity")
    return audit(load(""), load(".steps"), [load(".repeat0"), load(".repeat1")])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prefix", type=Path, required=True)
    print(json.dumps(summarize(cli.parse_args().prefix), indent=2))
