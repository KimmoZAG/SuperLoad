"""Validate two-rank live-cache and attention traces. Export comparisons only."""

import argparse
import json
import re
from pathlib import Path

from macro.qwen35_attention_results import LAYERS, audit
from macro.qwen35_results import read, require


def live_pages(tables, lengths, blocks, size):
    require(len(tables) == len(lengths) == 2 and size > 0, "unexpected block tables")
    result = []
    for row, length in zip(tables, lengths, strict=True):
        n = (length + size - 1) // size
        ids = row[:n]
        require(length > 0 and len(ids) == len(set(ids)) == n and
                all(type(i) is int and 0 <= i < blocks for i in ids), "invalid live block")
        result.append(ids)
    return result


def validate(e, step, layer, lengths):
    require((e["wave"], e["rank"], e["requests"], e["layer"], e["lengths"]) ==
            (step["wave"], step["rank"], step["requests"], layer, lengths), "wrong cache event")
    require(e["route"] in ("pa", "fia") and len(e["source"]) == len(e["cache"]) == 4
            and len(e["query"]) == 2 and len(e["outputs"]) == 3
            and all(len(pair) == 2 for pair in e["outputs"]), "malformed kernel capture")
    fields = [e["layout"], *e["source"], *e["cache"], *e["query"]]
    fields.extend(d for pair in e["outputs"] for d in pair)
    require(all(re.fullmatch("[a-f0-9]{64}", d) for d in fields), "invalid digest")
    require(e["query"][0] == step["stages"][f"{layer}.query"]
            and e["outputs"][0][0] == step["stages"][f"{layer}.attention"], "wrong layer boundary")


def inspect(rows, steps, ranks, caches):
    pairs = audit(rows, steps, ranks)
    require(len(caches) == 2, "missing cache rank")
    events, routes, mismatch, replay = {}, {}, [], []
    for rank, records in enumerate(caches):
        stream = iter(records)
        for n, row in enumerate(rows):
            wave = row["wave"]
            step = ranks[rank][4*n+3]
            lengths = [j["prompt_tokens"] + 2-i for i, j in enumerate(row["requests"])]
            for layer in LAYERS:
                e = next(stream, None)
                require(e is not None, "missing cache event")
                validate(e, step, layer, lengths)
                events[wave, rank, layer] = e
                routes[e["route"]] = routes.get(e["route"], 0) + 1
                for i, field in enumerate(("key", "value", "peer_key", "peer_value")):
                    if e["source"][i] != e["cache"][i]:
                        mismatch.append([wave, rank, layer, field])
                for i in (0, 1):
                    if len({pair[i] for pair in e["outputs"]}) > 1:
                        replay.append([wave, rank, layer, i])
        require(next(stream, None) is None, "extra cache event")

    for target, group in pairs.items():
        for pair in group:
            changes = []
            for rank in (0, 1):
                for layer in LAYERS:
                    a, b = (events[f"{rep}.{target}", rank, layer] for rep in pair["reps"])
                    if a["outputs"][0][0] == b["outputs"][0][0]:
                        continue
                    changes.append(dict(rank=rank, layer=layer, route=a["route"] == b["route"],
                                        layout=a["layout"] == b["layout"], query=a["query"] == b["query"],
                                        cache=a["cache"] == b["cache"], source=a["source"] == b["source"]))
                    break
            pair["first_output_change_by_rank"] = changes
    return dict(routes=routes, source_cache_mismatch=mismatch, replay_change=replay, comparisons=pairs)


def summarize(prefix):
    def load(suffix):
        return read(prefix.with_suffix(suffix + ".jsonl"))
    for suffix in (".rank0", ".rank1", ".decisions"):
        require(not load(suffix), "unexpected storage event")
    return inspect(load(""), load(".steps"), [load(".attention0"), load(".attention1")],
                   [load(".cache0"), load(".cache1")])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prefix", type=Path, required=True)
    print(json.dumps(summarize(cli.parse_args().prefix), indent=2))
