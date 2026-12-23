"""Audit an isolated TP2 scheduling replay, including the accepted device work."""

import json
import math
from collections import Counter, defaultdict

from macro.qwen35_cost_results import client_id, decision_map, inputs
from macro.qwen35_dynamic_results import check_index, pairs
from macro.qwen35_mixed_replay import confirmation, plan, serial_plan
from macro.qwen35_results import read, require
from superload.integrations.dynamic import BLOCK
from superload.integrations.prefix_store import prefix_key
from superload.integrations.reload_cost import ReloadCosts


def export(root):
    raw = (root / "frozen.json").read_bytes()
    require(raw == (root / "store/dynamic-index.json").read_bytes(), "index changed")
    manifest = json.loads(raw)
    entries, _ = check_index(manifest, 128)
    jobs = inputs(root, entries)
    prompts = json.loads((root / "dynamic-plan.json").read_bytes())[-32:]
    prompts.extend(json.loads((root / "hold4.json").read_bytes()))
    data = dict(manifest=manifest, jobs=jobs)
    for name in ("serial", "bench", "confirm"):
        options = json.loads((root / f"{name}.cfg").read_bytes())["kv_connector_extra_config"]
        for key in ("path", "stats_path"):
            options.pop(key)
        rows = read(root / f"{name}.jsonl")
        tokens = {j["request_id"]: prompts[j["record"] - 129]["prompt"]
                  for row in rows for j in row["requests"]}
        workers = [read(root / f"{name}.rank{rank}.jsonl") for rank in (0, 1)]
        for events in workers:
            for event in events:
                event["prefix_sha256"] = prefix_key(tokens[client_id(event)], event["tokens"])
        data[name] = dict(options=options, rows=rows, workers=workers,
                          decisions=read(root / f"{name}.decisions.jsonl"))
        if name != "serial":
            data[name]["steps"] = read(root / f"{name}.steps.jsonl")
    return data


def audit_run(run, jobs, entries, *, serial=False, confirm=False):
    cfg = run["options"]
    require(cfg["mode"] == "dynamic" and cfg["io"] == "direct" and cfg["snapshot_stride"] == 128
            and cfg["write_back"] is serial and cfg["verify_load"] is serial
            and cfg["reload_policy"] == "cost" and cfg["dynamic_store_mib"] == 8192
            and cfg.get("write_min_tokens", 0) == (4096 if serial else 0)
            and not cfg.get("async_write_mib"), "wrong service")
    events = pairs(run["workers"], serial)
    quotes = decision_map(run["decisions"], ReloadCosts(**cfg["reload_costs"]))
    expected = confirmation(jobs) if confirm else plan(jobs)
    if serial:
        expected = ((phase, None, None, wave, group, [salt])
                    for phase, wave, group, salt in serial_plan(jobs))
    loads, saves, seen = {}, set(), set()
    for row, spec in zip(run["rows"], expected, strict=True):
        phase, rep, policy, wave, group, flags = spec
        require((row["phase"], row.get("rep"), row.get("policy"), row["wave"]) == spec[:4]
                and 0 < row["elapsed_s"] < math.inf, "wrong wave or order")
        for j, target, salted in zip(row["requests"], group, flags, strict=True):
            rid = j["request_id"]
            require(rid not in seen and j["output_count"] == 16
                    and 0 < j["ttft_ms"] <= j["latency_ms"] <= row["elapsed_s"] * 1000
                    and all(j[k] == target[k] for k in ("record", "sha256", "prompt_tokens")),
                    "invalid response")
            seen.add(rid)
            n, digest = target["candidate_tokens"], target["prefix_sha256"]
            save = events.pop((rid, "write"), None)
            hit = events.pop((rid, "read"), None)
            quote = quotes.pop(rid, None)
            if phase == "populate" and n:
                require(save and save[0]["prefix_sha256"] == digest and save[0]["tokens"] == n
                        and digest not in saves, "missing or incorrect write")
                saves.add(digest)
            else:
                require(not save, "unexpected write")
            if salted or not n or phase == "populate":
                require(not quote and not hit, "unexpected access")
                continue
            require(quote and quote["tokens"] == n and bool(hit) == quote["reload"],
                    "bad decision or missing read")
            if hit:
                require(hit[0]["request_id"] == quote["request_id"]
                        and hit[0]["tokens"] == n and hit[0]["prefix_sha256"] == digest,
                        "wrong snapshot")
                loads[rid] = hit[0]
    require(not events and not quotes, "orphan event")
    if serial:
        require(saves == set(entries) == {e["prefix_sha256"] for e in loads.values()},
                "incomplete serial verification")
    return loads


def trace(rows, steps, loads):
    """Pair device offsets with worker reads before counting actual co-scheduling."""
    index = {}
    for i, row in enumerate(rows):
        for j in row["requests"]:
            rid = j["request_id"]
            index[rid] = (i, j["prompt_tokens"])
    offsets = {rid: e["tokens"] for rid, e in loads.items()}
    collocated = set()
    stats = defaultdict(Counter)
    previous, last = -1, -1
    internal = {}
    for step in steps:
        parts = step["prefill"]
        require(step["step"] > previous and parts and 0 <= step["decodes"] <= 8 - len(parts),
                "bad step")
        previous = step["step"]
        rids = [rid.rsplit("-", 2)[0] for rid, _, _ in parts]
        require(len(set(rids)) == len(rids) and all(rid in index for rid in rids), "bad step ID")
        i = index[rids[0]][0]
        policy = rows[i]["policy"]
        require(i >= last and all(index[rid][0] == i for rid in rids)
                and step["policy"] == policy, "mixed waves or policies")
        last = i
        both = len({offset > 0 for _, offset, _ in parts}) > 1
        require(policy != "by_state" or not both, "mixed initial states")
        require(policy != "single" or len(parts) == 1, "multiple prefills")
        stats[i]["steps"] += 1
        stats[i]["mixed_state"] += int(both)
        if any(rid in loads for rid in rids) and any(rid not in loads for rid in rids):
            require(policy != "by_source", "mixed reload and recompute")
            stats[i]["mixed_io"] += 1
            collocated.update(rid for rid in rids if rid not in loads)
        for k, (rid, (full, start, count)) in enumerate(zip(rids, parts)):
            require(internal.setdefault(rid, full) == full
                    and (rid not in loads or loads[rid]["request_id"] == full), "worker ID drift")
            length = index[rid][1]
            end = start + count
            require(offsets.get(rid, 0) == start and 0 <= start < end <= length,
                    f"invalid prefill coverage for {rid}")
            boundary = length // BLOCK * BLOCK
            partial = end < (boundary if start < boundary else length)
            stats[i]["extra_splits"] += int(partial)
            require(policy != "intact" or not k or not partial, "unexpected extra split")
            offsets[rid] = end
    require(all(offsets.get(rid) == p for rid, (_, p) in index.items()), "missing prefill")
    return stats, collocated
