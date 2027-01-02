"""Derive a restretched or output-capped Bailian replay window from a previous job's inputs.

Reads the `formal` serving plan and provenance produced by an earlier replay job,
scales every `arrival_ms` by `--arrival-stretch`, caps each request's `output_tokens`
at `--output-cap`, regenerates the public plan, and writes a new inputs directory
whose plan digests stay consistent, so the replay runner's provenance checks pass.
The published Qwen3-8B Bailian To-B rounds were derived with `--arrival-stretch 1`
and `3`, both with `--output-cap 256`.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from macro.sharegpt_serving import public_plan


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def transform(source, output, *, stretch, cap):
    source, output = Path(source), Path(output)
    plan = json.loads((source / "formal/serving-plan.json").read_bytes())
    provenance = json.loads((source / "provenance.json").read_bytes())
    if plan.get("arrival_mode") != "trace":
        raise ValueError("only trace-arrival plans can be restretched")
    if output.exists():
        raise ValueError("the output inputs directory must not exist yet")
    warmup = plan["trace_warmup_requests"]

    capped = 0
    for session in plan["sessions"]:
        session["arrival_ms"] = session["arrival_ms"] * stretch
        for request in session["requests"]:
            request["arrival_ms"] = request["arrival_ms"] * stretch
            if request["output_tokens"] > cap:
                request["output_tokens"] = cap
                capped += 1
    original_max_output = plan["max_output"]
    plan["max_output"] = min(original_max_output, cap)
    plan["time_scale"] = stretch

    (output / "formal").mkdir(parents=True)
    plan_path = output / "formal/serving-plan.json"
    plan_path.write_text(json.dumps(plan, separators=(",", ":")), encoding="utf-8")
    (output / "formal/public-serving-plan.json").write_text(
        json.dumps(public_plan(plan), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    window = provenance["windows"]["formal"]
    window["plan_sha256"] = digest(plan_path)
    timed = [request for session in plan["sessions"] for request in session["requests"]
             if request["trace_ordinal"] >= warmup]
    timed_first = min(request["arrival_ms"] for request in timed
                      if request["trace_ordinal"] == warmup)
    window["timed_output_tokens"] = sum(request["output_tokens"] for request in timed)
    provenance["transform"] = {
        "source_inputs": str(source),
        "arrival_stretch": stretch,
        "output_token_cap": cap,
        "original_max_output": original_max_output,
        "capped_requests": capped,
        "stretched_timed_arrival_span_s": (max(request["arrival_ms"] for request in timed)
                                           - timed_first) / 1000,
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"requests": len(timed) + warmup, "timed_requests": len(timed),
            "capped_requests": capped, "max_output": plan["max_output"],
            "plan_sha256": window["plan_sha256"],
            "timed_output_tokens": window["timed_output_tokens"],
            "timed_arrival_span_s": provenance["transform"]["stretched_timed_arrival_span_s"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="inputs directory of the previous job")
    parser.add_argument("--output", type=Path, required=True,
                        help="new inputs directory to create")
    parser.add_argument("--arrival-stretch", type=float, default=1.0,
                        help="multiply every trace arrival_ms by this factor")
    parser.add_argument("--output-cap", type=int, default=256,
                        help="cap each request's output_tokens at this value")
    args = parser.parse_args()
    if args.arrival_stretch <= 0:
        parser.error("--arrival-stretch must be positive")
    if args.output_cap < 1:
        parser.error("--output-cap must be at least 1")
    print(json.dumps(transform(args.source, args.output,
                               stretch=args.arrival_stretch, cap=args.output_cap), indent=2))


if __name__ == "__main__":
    main()
