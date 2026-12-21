"""Audit a paired row intervention without importing vLLM or reading request text."""

import argparse
import json
from pathlib import Path

from macro.qwen35_decode_results import compare, schedule, validate_scores
from macro.qwen35_gdn_results import check_metric
from macro.qwen35_intervention import MODES
from macro.qwen35_intervention_replay import SHAREGPT
from macro.qwen35_results import read, require


def expected_waves(include_text):
    groups = [("synthetic", 153, (132, 140))]
    if include_text:
        groups.extend(("sharegpt", r, (132 if i % 2 == 0 else 140,)) for i, r in enumerate(SHAREGPT))
    order = []
    for source, target, peers in groups:
        order.append((source, target, 0, "control"))
        order.extend((source, target, p, mode) for p in peers for mode in MODES)
    for rep in (0, 1):
        for source, target, peer, mode in (order if not rep else reversed(order)):
            yield f"{rep}.{source}.{target}.{peer}.{mode}", rep, target, peer, mode


def audit(rows, steps, events, *, include_text):
    require(len(events) == 2, "require two ranks")
    identities = {}
    ids = set()
    for row, spec in zip(rows, expected_waves(include_text), strict=True):
        wave, rep, record, peer, mode = spec
        require((row["wave"], row["rep"], row["mode"], row["policy"]) ==
                (wave, rep, mode, "single"), "wrong intervention order")
        require([j["record"] for j in row["requests"]] == ([record, peer] if peer else [record]),
                "wrong peer")
        for j in row["requests"]:
            validate_scores(j)
            identity = j["sha256"], j["prompt_tokens"]
            require(identities.setdefault(j["record"], identity) == identity and
                    j["request_id"] not in ids, "changed input or repeated ID")
            ids.add(j["request_id"])
    traces = schedule(rows, steps, {})
    actual = {step["step"]: step["spans"] for step in steps}
    logs = [iter(e) for e in events]
    results = []
    lookup = {row["wave"]: row["requests"][0] for row in rows}
    for row in rows:
        name, mode = row["wave"], row["mode"]
        target = lookup[name]
        trace = traces[target["request_id"]]
        rep, source, record, peer, _ = name.split(".")
        if peer == "0":
            require(all(len(batch) == 1 for _, batch, _ in trace), "not isolated")
            continue
        single = lookup[f"{rep}.{source}.{record}.0.control"]
        control = lookup[f"{rep}.{source}.{record}.{peer}.control"]
        ref_trace = traces[control["request_id"]]
        require([s[1] for s in trace] == [s[1] for s in ref_trace], "different scheduled spans")
        mixed = [(s, b) for s, b, p in trace if p and len(b) > p]
        require(len(mixed) == 1 and mixed[0][0] == trace[-15][0], "expected one mixed first decode")
        step, batch = mixed[0]
        require(batch[0] == (int(record), target["prompt_tokens"], 1) and
                batch[1] == (int(peer), 0, identities[int(peer)][1]), "unexpected mixed order")
        changes = {}
        for rank, stream in enumerate(logs):
            for stage in ("qkvz", "expert"):
                e = next(stream, None)
                require(e and (e["rank"], e["wave"], e["mode"], e["stage"]) == (rank, name, mode, stage)
                        and e["requests"] == [s[0] for s in actual[step]]
                        and e["rows"] == 1 + batch[1][2] and e["decodes"] == 1,
                        "operator and scheduler disagree")
                metric = e["difference"]
                require((metric is not None) == (mode in (stage, "both")), "wrong intervention mask")
                if metric is not None:
                    check_metric(metric)
                    changes[f"tp{rank}.{stage}"] = metric["changed"]
        require(target["top"][0] == control["top"][0] == single["top"][0],
                "target already differs before intervention")
        before = compare(single, control, traces)
        after = compare(single, target, traces)
        results.append(dict(wave=name, changed=changes,
                            control_split=before and before["token"],
                            split=after and after["token"],
                            output_matches_control=target["output_sha256"] == control["output_sha256"],
                            first_decode_scores_restored=single["top"][1] == target["top"][1],
                            first_decode_scores_changed=control["top"][1] != target["top"][1]))
    require(all(next(stream, None) is None for stream in logs), "extra operator rows")
    return results


def summarize(prefix, include_text):
    for suffix in ("decisions", "rank0", "rank1"):
        file = prefix.with_suffix(f".{suffix}.jsonl")
        require(file.exists() and not read(file), "expected sealed store with no external activity")
    return audit(read(prefix.with_suffix(".jsonl")), read(prefix.with_suffix(".steps.jsonl")),
                 [read(prefix.with_suffix(f".intervention{i}.jsonl")) for i in (0, 1)],
                 include_text=include_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--include-text", action="store_true")
    opts = parser.parse_args()
    print(json.dumps(summarize(opts.prefix, opts.include_text), indent=2))
