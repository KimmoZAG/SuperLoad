"""Fail closed on incomplete TP2 traces. Separate the paired trial and solo probes."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean

from macro.qwen35_adaptive import ARMS, options, schedule, verify_config
from macro.qwen35_dynamic_results import pairs
from macro.qwen35_pressure_results import audit_quote, check_manifest, client_id, timeline
from macro.qwen35_results import p95, read, require
from macro.qwen35_value_results import plans


def check_decision(q, cfg, tokens):
    key = str(tokens)
    row = cfg["reload_profile"][key]
    baseline = row["service_ms"]
    if "reload_feedback" in cfg:
        require(baseline / 2 <= q["service_ms"] <= 2 * baseline, "out of range feedback")
        cfg = cfg | dict(reload_profile={key: row | dict(service_ms=q["service_ms"])})
    audit_quote(q, cfg, tokens)
    return not math.isclose(q["service_ms"], baseline)


def audit(arm, rows, ranks, decisions, steps, manifest):
    plan, cfg = plans(), options(arm)
    refs, jobs, seen, wave, final = {}, {}, set(), {}, []
    for i, (r, (phase, keys)) in enumerate(zip(rows, schedule(), strict=True)):
        require((r["arm"], r["wave"], r["phase"]) == (arm, i, phase)
                and [j["record"] for j in r["requests"]] == list(keys), "unexpected trial sequence")
        for j in r["requests"]:
            rid = j["request_id"]
            p = plan[str(j["record"])]
            require(rid not in seen and j["output_count"] == 16 and j["sha256"] == p["sha256"]
                    and j["prompt_tokens"] == p["prompt_tokens"]
                    and all(re.fullmatch("[a-f0-9]{64}", j[k]) for k in ("first_sha256", "output_sha256"))
                    and 0 < j["ttft_ms"] <= j["latency_ms"] <= 1000 * r["elapsed_s"] < math.inf,
                    "invalid client record")
            seen.add(rid)
            wave[rid] = i
            if phase == "control":
                refs[j["record"]] = j
            if phase == "control2":
                final.append(j)
            if phase in ("hot", "burst", "solo"):
                jobs[rid] = ("probe", j)

    logs = []
    for stream in ranks:
        log = []
        for e in stream:
            rid = client_id(e)
            require(rid in jobs, "unknown transfer or salted control")
            key = str(jobs[rid][1]["record"])
            log.append(e | dict(prefix_sha256=plan[key]["prefix"]))
        logs.append(log)
    events = pairs(logs, False)
    for (_, kind), group in events.items():
        require(group[0]["snapshot_page"] == group[1]["snapshot_page"], "different rank offsets")
        for e in group:
            if kind == "write":
                require(("persist_ms" in e) == bool(cfg.get("async_write_mib")), "wrong write path")
                if "persist_ms" in e:
                    parts = [e[k] for k in ("stage_ms", "queue_ms", "persist_ms")]
                    require(min(parts) >= 0 and math.isclose(sum(parts), e["write_ms"]), "bad write timing")
            else:
                require(e["cached_prefix_tokens"] == 0, "partial external read")
    left, right = (timeline(stream, jobs, plan, True) for stream in logs)
    require(left == right, "inconsistent snapshot history")
    live, reads, writes = left
    require(not reads.keys() & writes.keys() and not any(writes.values()), "unexpected reuse of pages")
    require(check_manifest("probe", manifest, live) == sum(end-s for s, (end, _, _) in live.items()),
            "missing published snapshot")
    require(sum(end-s for s, (end, _, _) in live.items()) <= cfg["write_budget_mib"], "write budget")
    quotes, changes = {}, set()
    for q in decisions:
        rid = client_id(q)
        require(rid in jobs and rid not in quotes, "unknown or duplicate decision")
        key = str(jobs[rid][1]["record"])
        if check_decision(q, cfg, plan[key]["tokens"]):
            changes.add(rid)
        quotes[rid] = q
    require({k for k, q in quotes.items() if q["reload"]} == reads.keys()
            and all(quotes[k]["request_id"] == events[k, "read"][0]["request_id"] for k in reads),
            "read/decision mismatch")
    dispatched = []
    multi = 0
    for step in steps:
        group = [(k, "read") for k in step["reads"]] + [(k, "write") for k in step["writes"]]
        require(len({wave[k.rsplit("-", 2)[0]] for k, _ in group}) == 1, "mixed trial waves")
        dispatched.extend(group)
        multi += len(step["writes"]) > 1
    require(sorted(dispatched) == sorted((e["request_id"], e["event"]) for e in logs[0]),
            "dispatch/completion mismatch")

    def differences(group, field):
        return sum(j[field] != refs[j["record"]][field] for j in group)

    def metrics(phases):
        selected = [r for r in rows if r["phase"] in phases]
        group = [j for r in selected for j in r["requests"]]
        ids = {j["request_id"] for j in group}
        loaded = ids & reads.keys()
        consumed = {reads[k] for k in loaded}
        errors = [abs(quotes[k]["service_ms"] + quotes[k]["queue_ms"]
                      - max(e["ready_ms"] for e in events[k, "read"])) for k in loaded]
        return dict(requests=len(ids), reads=len(loaded), writes=len(ids & writes.keys()),
                    unused_writes=len((ids & writes.keys()) - consumed), adjusted_quotes=len(ids & changes),
                    ready_mae_ms=mean(errors) if errors else None,
                    first_diff=differences(group, "first_sha256"), exact_diff=differences(group, "output_sha256"),
                    ttft_p95_ms=p95([j["ttft_ms"] for j in group]),
                    output_tps=16 * len(ids) / sum(r["elapsed_s"] for r in selected))

    return dict(arm=arm, multi_write_batches=multi, measured=metrics({"burst", "hot"}),
                solo=metrics({"solo"}), control2_diff=differences(final, "output_sha256"))


def summary(root, arm):
    verify_config(root, arm)
    manifest = json.loads((root / "trial.store/dynamic-index.json").read_bytes())
    return audit(arm, read(root / "trial.jsonl"), [read(root / f"trial.rank{i}.jsonl") for i in (0, 1)],
                 read(root / "trial.decisions.jsonl"), read(root / "trial.steps.jsonl"), manifest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--arm", required=True, choices=ARMS)
    args = cli.parse_args()
    print(json.dumps(summary(args.root.resolve(), args.arm), indent=2, allow_nan=False))
