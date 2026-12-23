"""Test recurrence of exact per-input output variants in two readback runs."""
import argparse
import json
import re
from pathlib import Path

from audit import check, events, load

RELOAD = "468abb1543b6e750ce9a987ba0ef4d94c0a59f427f99bf9d4d1e4489209b0cfb"
WRITE = "b621ecaf569ef4aaa80d5918fa678f601f3e566b9d2ace64c25c63f8b9bb9f43"
IDS = set(range(129, 193))
ROUNDS = range(1, 5)


def index(run, plan, verified=False):
    reads = events(run, "read", verify=verified)
    check(not events(run, "write"), "unexpected write")
    rows, seen = {}, set()
    for row in run["rows"]:
        epoch, phase = row.get("epoch", 0), row["phase"]
        peers = [j["record"] for j in row["requests"] if j["request_id"] in reads]
        for j in row["requests"]:
            key, i = j["request_id"], j["record"]
            k = (epoch, phase, i)
            check(k not in rows and key not in seen, "duplicate job")
            seen.add(key)
            check(j["sha256"] == plan[i]["sha256"] and
                  j["prompt_tokens"] == plan[i]["prompt_tokens"], "input drift")
            if phase == "warmup":
                continue
            check(j["output_count"] == 16, "generation length")
            if phase in ("native", "control", "control2"):
                check(key not in reads, "salted read")
            out = (j["first_sha256"], j["output_sha256"])
            check(all(re.fullmatch("[0-9a-f]{64}", x) for x in out), "output digest")
            rows[k] = (out, peers)
    check(set(reads) <= seen, "orphan read")
    return rows


def compare(r, b):
    plan = {p["record"]: p for p in r["plan"]}
    check(set(plan) == IDS and len({p["sha256"] for p in plan.values()}) == 64, "plan")
    trial = index(r["trial"], plan)
    confirm = index(r["confirm"], plan, True)
    verify = index(b["runs"]["verify"], plan, True)
    serial = index(b["runs"]["serial"], plan, True)
    for table, phase, ids in [(confirm, "restart", set(range(129, 161))),
                              (verify, "verify", IDS)]:
        check({k[2] for k in table if k[1] == phase} == ids, "restart coverage")
    same, cross, stable, exact, hits, var = [], [], [], [], [], []
    cases = []
    for i in sorted(IDS):
        native = {trial[e, "native", i][0] for e in ROUNDS}
        if len(native) != 1:
            var.append(i)
        alt = {trial[e, "cost", i][0] for e in ROUNDS} - native
        if len(native) == 1 and alt:
            stable.append(i)
        ctrl = {verify[0, p, i][0] for p in ("control", "control2")}
        v, vreads = verify[0, "verify", i]
        if len(ctrl) != 1:
            cross.append(i)
        elif v not in ctrl:
            same.append(i)
        c, creads = confirm.get((0, "restart", i), (None, None))
        if c is not None and c not in native:
            hits.append(i)
        if len(ctrl) == 1 and v not in ctrl and v in alt:
            exact.append(i)
        for e in ROUNDS:
            n = trial[e, "native", i][0]
            y, reads = trial[e, "cost", i]
            if n == y:
                continue
            cases.append(dict(record=i, epoch=e, old_reads=reads,
                              old_first_changed=n[0] != y[0], in_old_controls=y in native,
                              old_controls_agree=len(native) == 1,
                              confirm_reads=creads, confirm_equal=None if c is None else c == y,
                              verify_reads=vreads, verify_equal=v == y,
                              verify_controls_agree=len(ctrl) == 1, verify_seen_in_controls=v in ctrl))
    common = sorted(i for e, p, i in serial if p == "verify")
    pivot = {}
    for i in common:
        sc = {serial[0, p, i][0] for p in ("control", "control2")}
        vc = {verify[0, p, i][0] for p in ("control", "control2")}
        s, sr = serial[0, "verify", i]
        v, vr = verify[0, "verify", i]
        pivot[i] = dict(serial_read=i in sr, concurrent_read=i in vr,
                        serial_controls_agree=len(sc) == 1, concurrent_controls_agree=len(vc) == 1,
                        same_controls=sc == vc, serial_matches=s in sc, concurrent_matches=v in vc,
                        serial_matches_any_size=any(s == trial[e, "size", i][0] for e in ROUNDS))
    check(len(cases) == 25, "old differences")
    return dict(old_variable=var, old_stable_with_difference=stable,
                confirm_outside_old_controls=hits,
                verify_discordant_controls=cross, verify_diff_with_agreeing_controls=same,
                verify_recurrent_noncontrol=exact, serial_intersection=pivot, cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reload", type=Path)
    p.add_argument("writeback", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(load(args.reload, RELOAD), load(args.writeback, WRITE)), indent=2))
