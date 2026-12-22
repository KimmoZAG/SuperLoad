"""Audit full attention through the first two decode steps without publishing tensor digests."""

import argparse
import json
import re
from itertools import combinations
from pathlib import Path

from macro.qwen35_attention_replay import TARGETS, waves
from macro.qwen35_decode_results import schedule, validate_scores
from macro.qwen35_results import read, require

LAYERS = tuple(range(3, 40, 4))
DECODE = ("input", "query", "key", "value", "attention", "gated", "projection", "mlp")
PREFILL = ("key", "value")


def compare(a, b):
    """Record the first differing full-attention layer per stage and step."""
    diffs = {}
    for step in range(4):
        changed = {}
        for layer in LAYERS:
            for stage in PREFILL if step < 2 else DECODE:
                key = f"{layer}.{stage}"
                ranks = [r for r in (0, 1) if a[step][r][key] != b[step][r][key]]
                if ranks:
                    changed.setdefault(stage, [layer, ranks])
        diffs[("prefill", "tail", "token2", "token3")[step]] = changed
    return diffs


def audit(rows, steps, ranks):
    require(len(ranks) == 2, "require two ranks")
    ids, identities = set(), {}
    for row, (wave, k) in zip(rows, waves(), strict=True):
        require((row["wave"], row["policy"]) == (wave, "single")
                and [j["record"] for j in row["requests"]] == [k, 132], "wrong replay")
        for j in row["requests"]:
            validate_scores(j)
            value = j["sha256"], j["prompt_tokens"]
            require(identities.setdefault(j["record"], value) == value
                    and j["request_id"] not in ids, "inconsistent prompt or ID")
            ids.add(j["request_id"])
    traces = schedule(rows, steps, {})
    actual = {s["step"]: s["spans"] for s in steps}
    streams = [iter(v) for v in ranks]
    obs, targets = {}, {}
    for row in rows:
        wave = row["wave"]
        target, peer = row["requests"]
        targets[wave] = target
        trace = traces[target["request_id"]]
        p, k = target["prompt_tokens"], target["record"]
        expected = [((k, 0, p - 64),), ((k, p - 64, 64),),
                    ((k, p, 1), (132, 0, 70)), ((k, p + 1, 1), (132, 70, 1))]
        require(len(trace) == 17 and [batch for _, batch, _ in trace[:4]] == expected
                and peer["prompt_tokens"] == 70, "unexpected decode layout")
        obs[wave] = []
        for i, (step, batch, _) in enumerate(trace[:4]):
            pair = []
            for rank, stream in enumerate(streams):
                e = next(stream, None)
                require(e and (e["rank"], e["wave"], e["step"]) == (rank, wave, i + 1)
                        and e["requests"] == [s[0] for s in actual[step]]
                        and e["rows"] == sum(n for _, _, n in batch), "wrong forward")
                fields = {f"{layer}.{stage}" for layer in LAYERS
                          for stage in (PREFILL if i < 2 else DECODE)}
                require(e["stages"].keys() == fields and all(re.fullmatch("[a-f0-9]{64}", d)
                        for d in e["stages"].values()), "invalid attention capture")
                pair.append(e["stages"])
            obs[wave].append(pair)
    require(all(next(s, None) is None for s in streams), "unexpected extra forward")

    out = {}
    for k in TARGETS:
        pairs = []
        for i, j in combinations(range(4), 2):
            a, b = f"{i}.{k}", f"{j}.{k}"
            x, y = targets[a], targets[b]
            top = list(zip(x["top"], y["top"], strict=True))
            split = next((t for t, (u, v) in enumerate(top, 1) if u[0][0] != v[0][0]), None)
            require((not split or split >= 3) and (split is None) == (x["output_sha256"] == y["output_sha256"]),
                    "unequal history before token 3 or output disagreement")
            scores = next((t for t, (u, v) in enumerate(top, 1) if u != v), None)
            pairs.append(dict(reps=[i, j], split=split, scores=scores, first=compare(obs[a], obs[b])))
        out[str(k)] = pairs
    return out


def summarize(prefix):
    def load(suffix):
        return read(prefix.with_suffix(suffix + ".jsonl"))
    for suffix in (".rank0", ".rank1", ".decisions"):
        require(not load(suffix), "unexpected storage event")
    return audit(load(""), load(".steps"), [load(".attention0"), load(".attention1")])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prefix", type=Path, required=True)
    print(json.dumps(summarize(cli.parse_args().prefix), indent=2))
