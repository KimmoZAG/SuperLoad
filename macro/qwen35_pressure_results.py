"""Audit rank logs, recycled pages, decisions and greedy outputs for the TP2 pressure run."""

import argparse
import gzip
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

from macro.qwen35_dynamic_results import pairs
from macro.qwen35_pressure import ARMS, CAPACITY, LONG, options, schedule
from macro.qwen35_pressure_replay import inputs, probe
from macro.qwen35_results import p95, read, require
from superload.integrations.dynamic import Entry
from superload.integrations.hybrid import PAGE
from superload.integrations.prefix_store import prefix_key


def client_id(event):
    return event["request_id"].rsplit("-", 2)[0]


def export(root, directory):
    plan = {}
    for record, job in inputs(directory).items():
        n = len(job["prompt"])
        length = n // 2048 * 2048
        require(prefix_key(job["prompt"], n) == job["sha256"], "wrong plan digest")
        plan[str(record)] = dict(sha256=job["sha256"], prompt_tokens=n, tokens=length,
                                 prefix=prefix_key(job["prompt"], length))
    data = dict(plan=plan)
    for name in ("probe", "pairs"):
        cfg = json.loads((root / f"{name}.cfg").read_bytes())["kv_connector_extra_config"]
        del cfg["stats_path"], cfg["path"]
        rows = read(root / f"{name}.jsonl")
        if name == "probe":
            for row in rows:
                row.setdefault("arm", "probe")
        records = {j["request_id"]: j["record"] for row in rows for j in row["requests"]}
        ranks = [read(root / f"{name}.rank{rank}.jsonl") for rank in (0, 1)]
        for events in ranks:
            for e in events:
                e["prefix_sha256"] = plan[str(records[client_id(e)])]["prefix"]
        store = root / f"{name}.store"
        manifests = {}
        for arm in (("probe",) if name == "probe" else ARMS):
            folder = store if arm == "probe" else store / arm
            manifests[arm] = json.loads((folder / "dynamic-index.json").read_bytes())
        data[name] = dict(config=cfg, rows=rows, ranks=ranks, manifests=manifests,
                          decisions=read(root / f"{name}.decisions.jsonl"),
                          steps=[] if name == "probe" else read(root / "pairs.steps.jsonl"))
    return data


def timeline(events, jobs, plan, serial):
    live, reads, overwritten = {}, {}, {}
    for e in events:
        rid = client_id(e)
        require(rid in jobs, "unknown request")
        arm, j = jobs[rid]
        p = plan[str(j["record"])]
        start = e["snapshot_page"]
        first = 0 if serial else ARMS.index(arm) * CAPACITY
        end = start + e["bytes"] // PAGE
        require(type(start) is int and first <= start < end <= first + CAPACITY, "cross-partition access")
        require((p["tokens"], p["prefix"]) == (e["tokens"], e["prefix_sha256"]), "wrong prefix")
        if e["event"] == "write":
            overlap = {s for s, (stop, _, _) in live.items() if start < stop and s < end}
            if arm == "append":
                require(not overlap, "append overwrote a snapshot")
            overwritten[rid] = sorted(live.pop(s)[2] for s in overlap)
            live[start] = (end, p["prefix"], rid)
        else:
            require(start in live and live[start][:2] == (end, p["prefix"]), "stale or partial read")
            reads[rid] = live[start][2]
    return live, reads, overwritten


def check_manifest(arm, manifest, live):
    head = manifest["header"]
    require((head["capacity"], head["stride"], head["schema"]) == (CAPACITY, 128, 1), "wrong store")
    require(manifest.get("recycled", False) == (arm != "append"), "wrong store layout")
    base = 0 if arm == "probe" else ARMS.index(arm) * CAPACITY
    seen, used = set(), 0
    for item in manifest["entries"]:
        e = Entry(**item)
        start = base + e.first_page
        require(start in live and live[start][:2] == (start + e.blocks, e.key)
                and e.key not in seen and base <= start < start + e.blocks <= base + CAPACITY,
                "invalid final extent")
        used += e.blocks
        seen.add(e.key)
    return used


def audit_quote(quote, cfg, count):
    rates = cfg["reload_costs"]
    pages = Entry("", count, 0).blocks
    pending = quote["pending_pages"]
    require(type(pending) is int and pending >= 0 and quote["tokens"] == count and
            quote["pages"] == pages, "incorrect page charge")
    expected = dict(saved_ms=count * rates["prefill_us_per_token"] / 1000,
                    service_ms=rates["overhead_ms"] + 1000 * pages / rates["read_mib_s"],
                    margin_ms=rates["margin_ms"])
    expected.update(cfg.get("reload_profile", {}).get(str(count), {}))
    limited = False
    if cfg["reload_policy"] == "queued_cost":
        limit = cfg["reload_max_pending_mib"]
        limited = pending + pages > limit
        require(quote["limited"] is limited and quote["limit_mib"] == limit and
                0 <= quote["queue_ms"] < math.inf and pending <= limit, "bad queue limit")
    else:
        expected["queue_ms"] = 1000 * pending / rates["read_mib_s"]
    require(all(math.isclose(quote[k], v) for k, v in expected.items()), "bad quote")
    reload = (not limited and quote["saved_ms"] >
              quote["service_ms"] + quote["queue_ms"] + quote["margin_ms"])
    require(quote["reload"] is reload and quote["allocated_tokens"] == (count if reload else 0),
            "wrong cost decision")


def audit(run, plan, serial, *, trial=None):
    jobs, refs, totals = {}, {}, {}
    seen, wave_for = set(), {}
    arms = ("probe",) if serial else ARMS
    cfg = run["config"]
    require("reload_profile" not in cfg and "write_profile" not in cfg, "unexpected global profile")
    require(cfg["dynamic_store_mib"] == CAPACITY * len(arms) and cfg["verify_load"] is serial
            and not cfg["prefix_reuse"] and not cfg["host_cache_mib"] and cfg["write_back"]
            and cfg["write_min_tokens"] == 4096 and cfg["write_budget_mib"] == 3072
            and cfg["async_write_mib"] == (256 if serial else 0) and cfg["reload_order"] == "benefit"
            and cfg["io"] == "direct" and cfg["mode"] == "dynamic" and cfg["policy"] == "superload"
            and cfg["reload_costs"] == dict(prefill_us_per_token=55, read_mib_s=400 if serial else 800,
                                             overhead_ms=20, margin_ms=15), "unexpected experiment setup")
    if serial:
        require(cfg["eviction"] == "lru" and cfg["admission"] == "always" and
                cfg["async_reclaim_mib"] == 142 and cfg["reclaim_low_mib"] == 91 and
                cfg["reload_policy"] == "queued_cost" and cfg["reload_max_pending_mib"] == 256,
                "invalid serial policy")
    rows = run["rows"]
    expected = list(probe() if serial else schedule())
    if trial is not None:
        from macro.qwen35_value import SLOTS, schedule as trial_schedule, settings
        require(not serial and cfg["eviction"] == "append" and cfg["admission"] == "adaptive",
                "wrong trial base")
        arms = tuple(SLOTS)
        expected = list(trial_schedule())
    require(len(rows) == len(expected), "incomplete replay")
    for i, (row, (phase, arm, group)) in enumerate(zip(rows, expected)):
        require((row["wave"], row["phase"], row["arm"]) == (i, phase, arm)
                and tuple(j["record"] for j in row["requests"]) == group, "unexpected wave")
        require(0 < row["elapsed_s"] < math.inf, "invalid elapsed time")
        for j in row["requests"]:
            p = plan[str(j["record"])]
            require(j["request_id"] not in seen and j["sha256"] == p["sha256"]
                    and j["prompt_tokens"] == p["prompt_tokens"] and j["output_count"] == 16
                    and 0 < j["ttft_ms"] <= j["latency_ms"] <= row["elapsed_s"] * 1000
                    and all(re.fullmatch("[a-f0-9]{64}", j[k]) for k in ("first_sha256", "output_sha256")),
                    "bad client row")
            seen.add(j["request_id"])
            wave_for[j["request_id"]] = i
            if phase == "control":
                refs[j["record"]] = j
            if phase not in ("control", "control2", "warmup"):
                jobs[j["request_id"]] = (arm, j)
    events = pairs(run["ranks"], serial)
    for (rid, kind), ranks in events.items():
        require(ranks[0]["snapshot_page"] == ranks[1]["snapshot_page"], "different TP2 pages")
        if kind == "write":
            for e in ranks:
                require(("persist_ms" in e) is serial, "wrong write path")
                if serial:
                    times = [e[f] for f in ("stage_ms", "queue_ms", "persist_ms")]
                    require(min(times) >= 0 and math.isclose(sum(times), e["write_ms"]), "bad write times")
    for log in run["ranks"]:
        positions = [wave_for[client_id(e)] for e in log]
        require(positions == sorted(positions), "out-of-order transfer log")
    left, right = [timeline(rank, jobs, plan, serial) for rank in run["ranks"]]
    require(left == right, "ranks disagree on page reuse")
    live, reads, overwritten = left
    require(not reads.keys() & overwritten.keys(), "multiple transfers per request")
    quotes = {client_id(q): q for q in run["decisions"]}
    require(len(quotes) == len(run["decisions"]) and quotes.keys() <= jobs.keys(), "bad quote IDs")
    for rid, q in quotes.items():
        arm, job = jobs[rid]
        local = cfg if serial else cfg | (settings(arm, trial) if trial is not None else options(arm))
        audit_quote(q, local, plan[str(job["record"])]["tokens"])
    require(reads.keys() == {k for k, q in quotes.items() if q["reload"]}, "read/decision mismatch")

    def mismatches(field, records):
        return [j["record"] for j in records if refs[j["record"]][field] != j[field]]

    for rid in reads:
        require(events[rid, "read"][0]["request_id"] == quotes[rid]["request_id"], "wrong read ID")
    if not serial:
        accepted = []
        for step in run["steps"]:
            wave_ids = set()
            for key, event in (("reads", "read"), ("writes", "write")):
                for req in step[key]:
                    rid = req.rsplit("-", 2)[0]
                    require(jobs[rid][0] == step["arm"], "wrong arm")
                    accepted.append((req, event))
                    wave_ids.add(wave_for[rid])
            require(len(wave_ids) == 1, "step crosses multiple waves")
        require(sorted(accepted) == sorted((e["request_id"], e["event"]) for e in run["ranks"][0]),
                "scheduled transfers differ from workers")
    for arm in arms:
        measured = [r for r in rows if r["arm"] == arm and r["phase"] not in ("control", "control2", "warmup")]
        subset = [j for r in measured for j in r["requests"]]
        wall = sum(row["elapsed_s"] for row in measured)
        ids = {j["request_id"] for j in subset}
        loaded, saved = ids & reads.keys(), ids & overwritten.keys()
        written = sum(events[k, "write"][0]["bytes"] // PAGE for k in saved)
        used = check_manifest(arm, run["manifests"][arm], live)
        require(used <= written <= cfg["write_budget_mib"], "write budget violation")
        read_times = [max(e["ready_ms"] for e in events[k, "read"]) for k in loaded]
        write_times = [max(e["write_ms"] for e in events[k, "write"]) for k in saved]
        totals[arm] = dict(
            requests=len(subset), reads=len(loaded), writes=len(saved), candidates=len(ids & quotes.keys()),
            limited=sum(quotes[k].get("limited", False) for k in ids & quotes.keys()),
            dual_read_steps=sum(s["arm"] == arm and len(s["reads"]) == 2 for s in run["steps"]),
            read_mib=sum(events[k, "read"][0]["bytes"] // PAGE for k in loaded),
            written_mib=written, resident_mib=used, released_mib=written - used,
            overwrites=sum(bool(overwritten[k]) for k in saved),
            elapsed_s=wall, output_tps=16 * len(subset) / wall,
            ttft_p95_ms=p95([j["ttft_ms"] for j in subset]),
            ttft_median_ms=median(j["ttft_ms"] for j in subset),
            hbm_p95_ms=p95(read_times) if read_times else None,
            write_p95_ms=p95(write_times) if write_times else None,
            first_diff=mismatches("first_sha256", subset), full_diff=mismatches("output_sha256", subset),
            read_diff=mismatches("output_sha256", [j for j in subset if j["request_id"] in loaded]),
            disagreements=[dict(wave=wave_for[j["request_id"]], record=j["record"],
                                read=j["request_id"] in loaded, write=j["request_id"] in saved,
                                decision=j["request_id"] in quotes)
                           for j in subset if refs[j["record"]]["output_sha256"] != j["output_sha256"]],
        )
    if not serial:
        controls = [j for r in rows if r["phase"] == "control2" for j in r["requests"]]
        totals["control2"] = dict(first_diff=mismatches("first_sha256", controls),
                                  full_diff=mismatches("output_sha256", controls))
    return totals


def profile(run):
    """Descriptive slow-rank times. No counterfactual prefill measurement."""
    events = pairs(run["ranks"], False)
    quotes = {client_id(q): q for q in run["decisions"]}
    by_length = {}
    for count in sorted({e["tokens"] for e in run["ranks"][0]}):
        loaded, written = [], []
        above = 0
        for (rid, kind), ranks in events.items():
            if ranks[0]["tokens"] != count:
                continue
            if kind == "read":
                ready = max(r["ready_ms"] for r in ranks)
                loaded.append(ready)
                above += ready + quotes[rid]["margin_ms"] >= quotes[rid]["saved_ms"]
            else:
                written.append(max(r["write_ms"] for r in ranks))
        by_length[str(count)] = dict(
            reads=len(loaded), writes=len(written), above_estimated_savings=above,
            hbm_median_ms=median(loaded) if loaded else None,
            hbm_p95_ms=p95(loaded) if loaded else None,
            write_median_ms=median(written) if written else None,
            write_p95_ms=p95(written) if written else None,
        )
    return by_length


def summary(data):
    require(set(data["plan"]) == set(map(str, LONG)), "incorrect record set")
    results = {name: audit(data[name], data["plan"], name == "probe") for name in ("probe", "pairs")}
    results["profile"] = profile(data["pairs"])
    elapsed = {a: [r["elapsed_s"] for r in data["pairs"]["rows"] if r["arm"] == a
                   and r["phase"] not in ("control", "control2", "warmup")] for a in ARMS}
    results["paired"] = {}
    for before, after in [("append", "sync"), ("sync", "touch"), ("sync", "demand"),
                          ("demand", "early"), ("early", "queue"), ("sync", "early")]:
        delta = [1000 * (y - x) for x, y in zip(elapsed[before], elapsed[after], strict=True)]
        results["paired"][f"{before}/{after}"] = dict(faster=sum(d < 0 for d in delta),
                                                      median_delta_ms=median(delta), n=len(delta))
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("measurements", type=Path)
    cli.add_argument("--export", type=Path)
    cli.add_argument("--directory", type=Path)
    args = cli.parse_args()
    if args.export:
        if not args.directory:
            cli.error("--export requires --directory with both pinned inputs")
        data = export(args.export, args.directory)
        summary(data)
        payload = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        with args.measurements.open("xb") as out:
            out.write(gzip.compress(payload, mtime=0))
    raw = args.measurements.read_bytes()
    print(json.dumps(dict(sha256=hashlib.sha256(raw).hexdigest(),
                          results=summary(json.loads(gzip.decompress(raw)))), indent=2))


if __name__ == "__main__":
    main()
