"""Serial ShareGPT extension control. Keep token IDs local and publish hashes only."""

import argparse
import json
import time
from pathlib import Path

from macro.qwen35_dynamic_results import pairs
from macro.qwen35_results import matches_for, read, redact, require

CASES = [(0, 681, 824, 640), (2, 1298, 1361, 1280), (1, 2136, 2400, 2048), (3, 158, 2600, 128)]


def run(args):
    import requests

    batch = json.loads(args.plan.read_bytes())[0]

    def one(prompt, salted=False):
        requests.post(args.url + "/reset_prefix_cache", timeout=60).raise_for_status()
        body = dict(model="q35", prompt=prompt, max_tokens=8, ignore_eos=True,
                    temperature=0, return_token_ids=True)
        if salted:
            body["cache_salt"] = "isolated"
        before = time.perf_counter()
        response = requests.post(args.url + "/v1/completions", json=body, timeout=120)
        response.raise_for_status()
        result = response.json()
        return dict(request_id=result["id"], tokens=result["choices"][0]["token_ids"],
                    elapsed=time.perf_counter()-before)

    with (args.root/"confirm-client.jsonl").open("x", encoding="utf-8") as out:
        for i, n, m, _ in CASES:
            tokens = batch[i]["prompt"] + batch[1]["prompt"]
            print(json.dumps([one(tokens[:n]), one(tokens[:m], True), one(tokens[:m])]), file=out)
    with (args.root/"confirm-same.jsonl").open("x", encoding="utf-8") as out:
        for i, n, _, _ in CASES:
            print(json.dumps(one(batch[i]["prompt"][:n])), file=out)


def export(root):
    rows = read(root/"confirm-client.jsonl")
    repeats = read(root/"confirm-same.jsonl")
    for jobs, repeat in zip(rows, repeats, strict=True):
        jobs.append(repeat)
        for job in jobs:
            redact(job)
    return dict(rows=rows, workers=[read(root/f"confirm.rank{r}.jsonl") for r in (0, 1)])


def summarize(data):
    workers = data["workers"]
    # This control does not publish prefix keys from the private text.
    events = pairs([[dict(e, prefix_sha256=None) for e in rank] for rank in workers], True)
    rows = data["rows"]
    require(len(rows) == len(CASES), "missing control")
    writes = []
    ids = set()
    for (seed, full, restored, repeat), (_, n, m, length) in zip(rows, CASES, strict=True):
        for job in (seed, full, restored, repeat):
            require(job["output_count"] == 8 and job["request_id"] not in ids, "bad output")
            ids.add(job["request_id"])
        for job, kind in ((seed, "write"), (restored, "read"), (repeat, "read")):
            item = events.pop((job["request_id"], kind), None)
            require(item and item[0]["tokens"] == length, "unexpected boundary")
        if extra := events.pop((restored["request_id"], "write"), None):
            require(length < extra[0]["tokens"] <= m, "invalid extension")
            writes.append([n, m, extra[0]["tokens"]])
    require(not events, "unmatched control events")
    seed, full, restored, repeat = zip(*rows, strict=True)
    return dict(boundaries=[row[3] for row in CASES], extensions=writes,
                restore_vs_full=matches_for(full, restored), repeat_vs_seed=matches_for(seed, repeat))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--plan", type=Path, help="run the control using a private ShareGPT plan")
    args = parser.parse_args()
    if args.plan:
        run(args)
    if args.root:
        records = export(args.root)
        summarize(records)
        args.measurements.write_text(json.dumps(records, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summarize(json.loads(args.measurements.read_bytes())), indent=2))
