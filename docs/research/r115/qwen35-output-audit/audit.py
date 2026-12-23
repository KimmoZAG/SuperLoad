"""Offline comparison of two pinned, redacted SuperLoad archives. Python 3.10+."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path


def check(value, label):
    if not value:
        raise ValueError(label)


def load(path, digest):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == digest, f"wrong archive: {path}")
    return json.loads(gzip.decompress(data))


def client(event):
    return event["request_id"].rsplit("-", 2)[0]


def events(run, kind, verify=False):
    ranks = []
    for rank, logs in enumerate(run["workers"]):
        group = {}
        for ev in logs:
            if ev["event"] != kind:
                continue
            key = client(ev)
            check(key not in group and ev["rank"] == rank, "duplicate event or wrong rank")
            check(not verify or ev["verified"], "unverified read")
            group[key] = tuple(ev[k] for k in ("tokens", "bytes", "prefix_sha256"))
        ranks.append(group)
    check(len(ranks) == 2 and ranks[0] == ranks[1], "rank disagreement")
    return ranks[0]


def perf(rows):
    jobs = [j for r in rows for j in r["requests"]]
    seconds = math.fsum(r["elapsed_s"] for r in rows)
    check(all(j["output_count"] == 16 for j in jobs), "short response")
    times = sorted(j["ttft_ms"] for j in jobs)
    return dict(n=len(jobs), seconds=seconds, tps=len(jobs)*16/seconds,
                ttft_p95_ms=times[math.ceil(.95*len(jobs))-1])


def audit(data, out):
    trial = data["trial"]
    arms = ("native", "all", "size", "cost")
    rounds = range(1, 5)
    ids = range(129, 193)
    plan = {p["record"]: p for p in data["plan"]}
    check(set(plan) == set(ids) and len({p["sha256"] for p in plan.values()}) == 64, "plan")
    reads = events(trial, "read")
    check(not events(trial, "write"), "unexpected write")
    quotes = {client(q): q for q in trial["decisions"]}
    check(len(quotes) == len(trial["decisions"]), "duplicate estimate")
    rows = [r for r in trial["rows"] if r["epoch"]]
    jobs, waves, seen = {}, {}, set()
    for row in trial["rows"]:
        a, e, w = (row[k] for k in ("phase", "epoch", "wave"))
        wave = (a, e, w)
        check(wave not in waves and a in arms and 0 <= e <= 4 and 0 <= w < 8, "wave")
        waves[wave] = []
        check([j["record"] for j in row["requests"]] == list(ids[8*w:8*w+8]), "wave inputs")
        for j in row["requests"]:
            i, key = j["record"], j["request_id"]
            p = plan[i]
            check(key not in seen and all(j[k] == p[k] for k in ("sha256", "prompt_tokens")), "input")
            seen.add(key)
            jobs[a, e, i] = j
            n = p["candidate_tokens"]
            q = quotes.get(key)
            expect = a == "all" and n > 0
            if n and a in ("cost", "size"):
                check(q and q["tokens"] == n and (a != "size" or q["pending_pages"] == 0), "quote")
                expect = .055*n > 20 + 2.5*(q["pages"]+q["pending_pages"]) + 15
                check(q["reload"] == expect and q["allocated_tokens"] == n*expect, "decision")
            else:
                check(q is None, "unexpected quote")
            check((key in reads) == expect, "read vs decision")
            if expect:
                tokens, count, prefix = reads[key]
                check((tokens, prefix) == (n, p["prefix_sha256"]), "prefix")
                waves[wave].append(i)
    check(len(waves) == 160 and set(reads) | set(quotes) <= seen, "coverage")

    def h(e, i, a="native", field="output_sha256"):
        return jobs[a, e, i][field]

    def group(a, e, i):
        return waves[a, e, (i-129)//8]

    first = "first_sha256"
    aa = {}
    for x, y in itertools.combinations(rounds, 2):
        aa[f"{x}-{y}"] = {k: [i for i in ids if h(x,i,field=k) != h(y,i,field=k)]
                          for k in (first, "output_sha256")}
    result = dict(recompute_differences=aa, arms={})
    for a in arms:
        selected = [r for r in rows if r["phase"] == a]
        obs = [(e, i) for e in rounds for i in ids]
        transfers = [reads[j["request_id"]] for r in selected for j in r["requests"]
                     if j["request_id"] in reads]
        result["arms"][a] = dict(
            **perf(selected), reads=len(transfers), mib_per_rank=sum(x[1] for x in transfers)/2**20,
            rounds=[perf([r for r in selected if r["epoch"] == e])["tps"] for e in rounds],
            first_equal=sum(h(e,i,a,first) == h(e,i,"native",first) for e,i in obs),
            full_equal=sum(h(e,i,a) == h(e,i) for e,i in obs))

    cases, changes = [], []
    strata, paired = Counter(), Counter()
    changed_waves = set()
    for e in rounds:
        for i in ids:
            w = (i-129)//8
            native, size, cost = (h(e,i,a) for a in ("native","size","cost"))
            outputs = {h(x,i) for x in rounds}
            c, s = group("cost", e, i), group("size", e, i)
            exposure = "self" if i in c else "peer" if c else "none"
            action = "read" if i in c else "decline" if plan[i]["candidate_tokens"] else "miss"
            for key in (exposure, action):
                strata[key + "_total"] += 1
                strata[key + "_diff"] += int(cost != native)
            paired["both" if cost == size == native else "cost_only" if cost == native
                   else "size_only" if size == native else "neither"] += 1
            paired["different_outputs"] += int(size != cost)
            paired["different_outputs_same_wave_reads"] += int(size != cost and c == s)
            if c != s:
                changed_waves.add((e,w))
            if (i in c) != (i in s):
                q = quotes[jobs["cost",e,i]["request_id"]]
                changes.append(dict(epoch=e, record=i, pending_pages=q["pending_pages"],
                                    saved_ms=q["saved_ms"], service_ms=q["service_ms"],
                                    queue_ms=q["queue_ms"], margin_ms=q["margin_ms"],
                                    size_read=i in s, cost_read=i in c,
                                    size_match=size == native, cost_match=cost == native))
            if cost != native:
                cases.append(dict(epoch=e, wave=w, record=i, prompt=plan[i]["prompt_tokens"],
                                  candidate=plan[i]["candidate_tokens"], action=action,
                                  exposure=exposure, wave_reads="|".join(map(str,c)),
                                  first_diff="1" if h(e,i,"cost",first) != h(e,i,"native",first) else "2-16",
                                  native_variants=len(outputs), seen_in_native=cost in outputs,
                                  size_eq_native=size == native, size_eq_cost=size == cost,
                                  all_eq_native=h(e,i,"all") == native))
    result.update(strata=strata, paired_matches=paired, queue_changes=changes,
                  cases_on_stable_inputs=sum(c["native_variants"] == 1 for c in cases),
                  cases_seen_in_native=sum(c["seen_in_native"] for c in cases),
                  changed_wave_seconds={})
    for a in ("size", "cost"):
        result["changed_wave_seconds"][a] = {
            label: math.fsum(r["elapsed_s"] for r in rows if r["phase"] == a and
                             (((r["epoch"], r["wave"]) in changed_waves) == changed))
            for changed,label in [(True,"changed"), (False,"unchanged")]}
    check(len(cases) == 25 and len(changes) == 4, "case count")
    with (out / "cases.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cases[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    return result


def writeback(data, plan):
    check(all(all(x[k] == v for k,v in y.items()) for x,y in zip(plan,data["plan"],strict=True)),
          "input plan changed")
    result = {}
    for arm, run in data["runs"].items():
        rows = [r for r in run["rows"] if r["phase"] != "warmup"]
        jobs = {(r["phase"],j["record"]): j for r in rows for j in r["requests"]}
        check(len(jobs) == sum(len(r["requests"]) for r in rows), "duplicate")
        check(all(j["sha256"] == plan[i-129]["sha256"] and j["output_count"] == 16
                  for (_,i),j in jobs.items()), "inputs or output length")
        restart = arm in ("serial", "verify")
        reads = events(run, "read", restart)
        writes = events(run, "write")
        def different(phase, field="output_sha256"):
            return [i for (p,i),j in jobs.items() if p == phase and
                    j[field] != jobs["control",i][field]]
        entry = result[arm] = dict(aa_diff=different("control2"))
        if restart:
            entry.update(verify_diff=different("verify"), first_diff=different("verify","first_sha256"),
                         read_records=[i for (p,i),j in jobs.items() if p=="verify" and j["request_id"] in reads],
                         n=sum(p=="verify" for p,i in jobs))
            continue
        phases = ("cold","repeat","repeat2")
        entry["response"] = {name:perf([r for r in rows if r["phase"] in part])
                              for name,part in [("empty",phases[:1]),("replays",phases[1:]),("total",phases)]}
        entry["mib_written_per_rank"] = sum(x[1] for x in writes.values()) / 2**20
        entry["writes"] = {p:sum(j["request_id"] in writes for (a,i),j in jobs.items() if a==p)
                           for p in phases}
        entry["full_diff"] = {p:different(p) for p in phases}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reload", type=Path)
    parser.add_argument("writeback", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = load(args.reload, "468abb1543b6e750ce9a987ba0ef4d94c0a59f427f99bf9d4d1e4489209b0cfb")
    other = load(args.writeback, "b621ecaf569ef4aaa80d5918fa678f601f3e566b9d2ace64c25c63f8b9bb9f43")
    args.out.mkdir(exist_ok=True, parents=True)
    result = audit(data, args.out)
    result["writeback"] = writeback(other, data["plan"])
    (args.out / "audit.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
