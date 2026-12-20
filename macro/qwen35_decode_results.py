"""Audit TP2 token ranges and compare top-five scores only up to the first different pick."""

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from statistics import median

from macro.qwen35_cost_results import client_id, decision_map, inputs
from macro.qwen35_decode_replay import plan
from macro.qwen35_decode_isolation import isolation_plan
from macro.qwen35_path_replay import path_plan
from macro.qwen35_target_replay import target_plan
from macro.qwen35_dynamic_results import check_index, pairs
from macro.qwen35_results import read, require
from superload.integrations.reload_cost import ReloadCosts


def export(root, name, manifest, *, path=False):
    entries, _ = check_index(manifest, 128)
    jobs = inputs(root, entries)
    options = json.loads((root / f"{name}.cfg").read_bytes())["kv_connector_extra_config"]
    options.pop("stats_path")
    options.pop("path")
    rows = read(root / f"{name}.jsonl")
    if path and name == "path":
        rows.extend(read(root / f"{name}.target.jsonl"))
    elif name not in ("decode", "width"):
        rows = [dict(phase=row["phase"], policy="single", requests=[row["request"]]) for row in rows]
        rows.extend(read(root / f"{name}.peers.jsonl"))
    lookup = {j["request_id"]: jobs[j["record"] - 129] for row in rows for j in row["requests"]}
    workers = [read(root / f"{name}.rank{i}.jsonl") for i in (0, 1)]
    for events in workers:
        for e in events:
            e["prefix_sha256"] = lookup[client_id(e)]["prefix_sha256"]
    return dict(jobs=jobs, manifest=manifest, options=options, rows=rows, workers=workers,
                decisions=read(root / f"{name}.decisions.jsonl"), steps=read(root / f"{name}.steps.jsonl"))


def validate_scores(j):
    require(j["output_count"] == len(j["top"]) == 16 and
            j["first_sha256"] == j["top"][0][0][0], "wrong greedy trace")
    for candidates in j["top"]:
        scores = [s for _, s in candidates]
        require(len(candidates) == len({h for h, _ in candidates}) == 5
                and all(len(h) == 64 and math.isfinite(s) and s <= 0 for h, s in candidates)
                and scores == sorted(scores, reverse=True), "invalid top five")


def schedule(rows, steps, hits):
    """Step that finishes the prompt emits output #1. Each later step emits one token."""
    jobs = {j["request_id"]: (i, j) for i, row in enumerate(rows) for j in row["requests"]}
    traces = defaultdict(list)
    offsets = {rid: hit["tokens"] for rid, hit in hits.items()}
    last = wave = -1
    full_ids = {}
    for step in steps:
        require(step["step"] > last and step["spans"], "empty or unordered step")
        last = step["step"]
        rids = [full.rsplit("-", 2)[0] for full, _, _ in step["spans"]]
        require(len(rids) == len(set(rids)) and all(rid in jobs for rid in rids), "bad step IDs")
        index = jobs[rids[0]][0]
        require(index >= wave and all(jobs[rid][0] == index for rid in rids)
                and rows[index]["policy"] == step["policy"], "overlap between waves")
        wave = index
        batch = []
        prefills = 0
        for rid, (full, start, count) in zip(rids, step["spans"], strict=True):
            j = jobs[rid][1]
            prompt = j["prompt_tokens"]
            require(full_ids.setdefault(rid, full) == full
                    and (rid not in hits or full == hits[rid]["request_id"]), "worker ID mismatch")
            require(start == offsets.get(rid, 0) and count > 0, "token coverage gap")
            if start < prompt:
                require(start + count <= prompt, "crossed prefill boundary")
                prefills += 1
            else:
                require(count == 1 and start < prompt + 15, "invalid decode")
            batch.append((j["record"], start, count))
            offsets[rid] = start + count
        require(step["policy"] != "single" or prefills <= 1, "multiple single-policy prefills")
        for rid in rids:
            traces[rid].append((last, tuple(batch), prefills))
    for rid, (_, j) in jobs.items():
        require(offsets.get(rid) == j["prompt_tokens"] + 15 and len(traces[rid]) >= 16,
                "incomplete output trace")
    return traces


def audit(data, probe=False, *, path=False, width=False):
    cfg = data["options"]
    require(cfg["mode"] == "dynamic" and cfg["io"] == "direct" and cfg["reload_policy"] == "cost"
            and cfg["write_back"] is False and cfg["verify_load"] is False, "wrong service")
    entries, _ = check_index(data["manifest"], 128)
    jobs = data["jobs"]
    require([j["record"] for j in jobs] == list(range(129, 193)), "plan drift")
    require(all(entries.get(j["prefix_sha256"], 0) == j["candidate_tokens"] < j["prompt_tokens"]
                for j in jobs), "prefix drift")
    events = pairs(data["workers"], False)
    quotes = decision_map(data["decisions"], ReloadCosts(**cfg["reload_costs"]))
    seen, hits = set(), {}
    if path or width:
        expected = chain(
            ((label, rep, "single", None, group) for rep, label, group in path_plan(jobs)),
            () if width else target_plan(jobs))
    elif probe:
        expected = chain(
            ((phase, None, "single", None, [jobs[i-129]])
             for phase in ("baseline", "probe", "repeat") for i in (153, 150)),
            ((label, rep, "single", None, group) for rep, label, group in isolation_plan(jobs)))
    else:
        expected = plan(jobs)
    for row, spec in zip(data["rows"], expected, strict=True):
        require((row["phase"], row.get("rep"), row["policy"], row.get("wave")) == spec[:4],
                "unexpected wave order")
        for j, job in zip(row["requests"], spec[4], strict=True):
            rid = j["request_id"]
            require(rid not in seen and all(j[k] == job[k] for k in ("record", "sha256", "prompt_tokens")),
                    "input mismatch or duplicate")
            seen.add(rid)
            validate_scores(j)
            q = quotes.pop(rid, None)
            event = events.pop((rid, "read"), None)
            n = job["candidate_tokens"]
            if n and (row["phase"] == "reload" or probe and j["record"] == 150):
                require(q and q["tokens"] == n and q["reload"] == bool(event), "read decision mismatch")
            else:
                require(not q and not event, "unexpected cache usage")
            if event:
                hit = event[0]
                require(hit["request_id"] == q["request_id"] and hit["tokens"] == n
                        and hit["prefix_sha256"] == job["prefix_sha256"], "wrong restored prefix")
                hits[rid] = hit
            if probe:
                require(bool(event) == (j["record"] == 150), "wrong probe source")
    require(not events and not quotes, "extra I/O")
    return hits, schedule(data["rows"], data["steps"], hits)


def snapshot(trace, i):
    step, batch, prefills = trace[-16 + i]
    return dict(step=step, prefills=prefills, decodes=len(batch) - prefills,
                token_count=sum(n for _, _, n in batch), spans=batch)


def compare(a, b, traces):
    require(a["sha256"] == b["sha256"] and a["record"] == b["record"], "unpaired inputs")
    first = next((i for i, (left, right) in enumerate(zip(a["top"], b["top"], strict=True))
                  if left[0][0] != right[0][0]), None)
    require((first is None) == (a["output_sha256"] == b["output_sha256"]), "digest disagreement")
    if first is None:
        return None
    left, right = a["top"][first], b["top"][first]
    ta, tb = (traces[j["request_id"]] for j in (a, b))

    def rank(candidates, token):
        return next((k+1 for k, (h, _) in enumerate(candidates) if h == token), None)

    def history(steps):
        return [s[1] for s in steps[:len(steps)-15+first]]

    sa, sb = snapshot(ta, first), snapshot(tb, first)
    # The token histories are identical through the input of this step. A
    # different pick makes subsequent conditional scores incomparable.
    changed = next(i for i in range(first + 1) if a["top"][i] != b["top"][i])
    earlier_gap = False
    for left_scores, right_scores in zip(a["top"][:first], b["top"][:first]):
        gap_a = left_scores[0][1] - left_scores[1][1]
        gap_b = right_scores[0][1] - right_scores[1][1]
        if not math.isclose(gap_a, gap_b, rel_tol=0, abs_tol=1e-5):
            earlier_gap = True
            break
    return dict(record=a["record"], token=first + 1, left_gap=left[0][1] - left[1][1],
                right_gap=right[0][1] - right[1][1], right_rank_in_left=rank(left, right[0][0]),
                left_rank_in_right=rank(right, left[0][0]), left=sa, right=sb,
                first_top5_change=changed+1, earlier_margin_change=earlier_gap,
                same_step_spans=sa["spans"] == sb["spans"], same_history=history(ta) == history(tb))


def counts(rows):
    diffs = [d for d in rows if d]
    gaps = [min(d["left_gap"], d["right_gap"]) for d in diffs]
    return dict(n=len(rows), full=len(rows)-len(diffs), first=len(rows)-sum(d["token"] == 1 for d in diffs),
                split_at=dict(sorted(Counter(str(d["token"]) for d in diffs).items())),
                tied=sum(g == 0 for g in gaps), median_smaller_gap=median(gaps) if gaps else None,
                earlier_margin_change=sum(d["earlier_margin_change"] for d in diffs),
                earlier_top5_change=sum(d["first_top5_change"] < d["token"] for d in diffs),
                swapped_top_two=sum(d["left_rank_in_right"] == d["right_rank_in_left"] == 2 for d in diffs),
                same_step_spans=sum(d["same_step_spans"] for d in diffs),
                same_history=sum(d["same_history"] for d in diffs))


def summary(data):
    hits, traces = audit(data)
    requests = {(row["phase"], row["rep"], row["policy"], j["record"]):j
                for row in data["rows"] for j in row["requests"]}
    result = dict(requests=len(requests), steps=len(data["steps"]))
    for policy in ("shared", "single"):
        by_group = defaultdict(list)
        for rep in (0, 1):
            for record in range(129, 193):
                a, b = (requests[phase, rep, policy, record] for phase in ("control", "reload"))
                hit = b["request_id"] in hits
                split = compare(a, b, traces)
                if split:
                    split.update(rep=rep, read=hit)
                by_group["paired"].append(split)
                by_group["read" if hit else "recompute"].append(split)
                ref = requests.get(("serial", rep, "single", record))
                if ref:
                    by_group["serial_control"].append(compare(ref, a, traces))
                    by_group["serial_replay"].append(compare(ref, b, traces))
                if rep == 0:
                    for phase, x in (("control", a), ("reload", b)):
                        by_group[phase + "_repeat"].append(compare(x, requests[phase, 1, policy, record], traces))
        result[policy] = {k: counts(v) for k, v in by_group.items()}
        result[policy]["divergences"] = [d for d in by_group["paired"] if d]
    result["serial_repeat"] = counts([compare(j, requests[phase, 1, policy, record], traces)
                                      for (phase, rep, policy, record), j in requests.items()
                                      if phase == "serial" and rep == 0])
    result["actual_reads_with_serial_reference"] = []
    for (phase, rep, policy, record), j in requests.items():
        if j["request_id"] not in hits or record not in (137, 150, 161):
            continue
        ref = requests["serial", rep, "single", record]
        control = requests["control", rep, policy, record]
        result["actual_reads_with_serial_reference"].append(dict(
            record=record, rep=rep, policy=policy,
            serial_control=compare(ref, control, traces), serial_read=compare(ref, j, traces),
            control_read=compare(control, j, traces)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export:
        root = args.export
        manifest = json.loads((root / "frozen.json").read_bytes())
        data = export(root, "decode", manifest)
    else:
        data = json.loads(gzip.decompress(args.archive.read_bytes()))
    report = summary(data)
    if args.export:
        args.archive.write_bytes(gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0))
    print(json.dumps(report, indent=2))
