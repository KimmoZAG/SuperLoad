"""Chronological offline checks against the two pinned TP2 archives."""

import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

from macro.qwen35_marginal_results import MARGIN, summary as calibrate
from macro.qwen35_results import require
from macro.qwen35_value_results import plans, summary as validate_trial

ROOT = Path(__file__).parent / "diagnostics"
INPUTS = {
    "marginal": "d58b55807e39177baf5273a6bc1c2a401db889775eba8d2f61e705785b4632e5",
    "value": "b3339d393214f6780ab4caffd6429d6d502120bb87f7cf96f76ff4fe43ac8a42",
}


def load(name):
    data = (ROOT / f"qwen35-{name}-20261222/measurements.json.gz").read_bytes()
    require(hashlib.sha256(data).hexdigest() == INPUTS[name], "changed archive")
    return json.loads(gzip.decompress(data))


def forecast(records, profile, alpha, *, confirm=False, scale=1.0):
    # The archive does not record inter-request idle time. Assume no expiry.
    estimates, errors, decisions = {}, {}, []
    previous = {}
    for r in records:
        require(r["rep"] in (2, 3), "expected held-out passes")
        key = str(r["tokens"])
        initial = profile[key]["service_ms"]
        pred = estimates.get(key, initial)
        accepted = profile[key]["saved_ms"] > pred + MARGIN
        observed = r["service_ms"] * scale
        errors.setdefault(key, []).append(abs(pred - observed))
        decisions.append(dict(record=r["record"], rep=r["rep"], predict_ms=pred,
                              service_ms=observed, admit=accepted))
        if accepted:
            bounded = max(initial / 2, min(initial * 2, observed))
            if confirm:
                direction = 0 if abs(bounded - initial) <= initial * 0.1 else (1 if bounded > initial else -1)
                old = previous.get(key)
                previous[key] = direction
                if old != direction:
                    continue
                if not direction:
                    estimates[key] = initial
                    continue
            estimates[key] = pred + alpha * (bounded - pred)
    return dict(alpha=alpha, confirm_pct=10 if confirm else None, scale=scale,
                mae_ms=mean(x for group in errors.values() for x in group),
                by_tokens_ms={k: mean(v) for k, v in errors.items()},
                admitted=sum(d["admit"] for d in decisions), predictions=decisions)


def opportunities(rows, plan, profile, gap):
    # Use submission order. Two distinct records per wave, no prefix aliases.
    last, counts, streak, first = {}, {}, {}, {}
    hot_wave = pos = 0
    for row in rows:
        if row["arm"] != "early":
            continue
        if row["phase"] == "hot":
            hot_wave += 1
        for job in row["requests"]:
            pos += 1
            k = str(job["record"])
            p = profile[str(plan[k]["tokens"])]
            prior = counts.get(k, 0)
            counts[k] = prior + 1
            score = prior
            if gap is not None:
                run = streak[k] if k in last and pos - last[k] <= gap else 0
                streak[k] = run + 1
                last[k] = pos
                score = run * 4 if run + 1 >= 4 else run
            if min(p["max_hits"], score) * p["gain_ms"] > p["write_ms"]:
                first.setdefault(k, dict(phase=row["phase"], hot_wave=hot_wave, visit=prior + 1))
    return first


def summary():
    fit = calibrate(load("marginal"))
    run = load("value")
    observed = validate_trial(run)
    require(all(run["profile"][k] == fit[k] for k in ("reload_profile", "write_profile")),
            "mismatched calibration")
    held = [r for r in fit["pairs"] if r["rep"] >= 2]
    plan = plans()
    def scenario(scale):
        return {name: forecast(held, fit["reload_profile"], alpha, confirm=confirm, scale=scale)
                for name, alpha, confirm in (("static", 0, False), ("feedback", 0.25, False),
                                             ("confirmed", 0.25, True))}
    first = {label: opportunities(run["rows"], plan, fit["write_profile"], gap)
             for label, gap in (("lifetime", None), ("gap2", 2), ("gap3", 3))}
    require(sorted([int(k), d["visit"]] for k, d in first["lifetime"].items()) ==
            sorted(observed["guarded_write_visits"]), "historical admission mismatch")
    return dict(input_sha256=INPUTS, held_out=len(held), recorded=scenario(1),
                synthetic_slow=scenario(1.25), synthetic_fast=scenario(0.75), first_eligible=first)


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2, allow_nan=False))
