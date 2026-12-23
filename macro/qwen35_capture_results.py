"""Check cold writes and summarize GDN plane errors on the same two devices."""

import argparse
import gzip
import json
import math
from pathlib import Path

from macro.qwen35_cost_results import client_id
from macro.qwen35_dynamic_results import check_index, pairs
from macro.qwen35_mixed_results import records, timing
from macro.qwen35_results import read, require


def export(root, jobs):
    by_key = json.loads((root / "capture.json").read_bytes())
    data = {}
    for name in ("shared", "single"):
        cfg = json.loads((root / f"{name}.cfg").read_bytes())["kv_connector_extra_config"]
        cfg.pop("path")
        cfg.pop("stats_path")
        manifest = json.loads((root / (name + "store") / "dynamic-index.json").read_bytes())
        rows = read(root / f"{name}.jsonl")
        requests = {j["request_id"]: jobs[j["record"] - 129] for j in records(rows)}
        workers = [read(root / f"{name}.rank{r}.jsonl") for r in (0, 1)]
        for events in workers:
            for e in events:
                e["prefix_sha256"] = requests[client_id(e)]["prefix_sha256"]
        require(not read(root / f"{name}.decisions.jsonl"), "unexpected read decision")
        data[name] = dict(manifest=manifest, options=cfg, workers=workers, rows=rows,
                          snapshots=by_key[name])
    return data


def errors(ranks, dtype):
    planes = [p for r in ranks for p in r["planes"] if p["dtype"] == dtype]
    require(len(planes) == 60 and all(0 <= p["changed"] <= p["count"]
            and all(0 <= p[f] < math.inf for f in ("sse", "reference_sq", "max_abs"))
            for p in planes), "invalid GDN data")
    # The archived report is compared exactly. Python 3.10 and 3.12 use
    # different float algorithms for sum(), especially visible across layers.
    reference = math.fsum(p["reference_sq"] for p in planes)
    require(reference > 0, "zero reference")
    return dict(relative_l2=math.sqrt(math.fsum(p["sse"] for p in planes) / reference),
                max_abs=max(p["max_abs"] for p in planes),
                first_difference=min((p["layer"] for p in planes if p["changed"]), default=None))


def summary(data, base, serial):
    report = {}
    originals, _ = check_index(base["manifest"], 128)
    require(originals.keys() == serial.keys(), "wrong reference store")
    for name in ("shared", "single"):
        run = data[name]
        entries, _ = check_index(run["manifest"], 128)
        require(run["manifest"]["header"] == base["manifest"]["header"] and
                run["options"] == dict(base["serial"]["options"], prefill_policy=name),
                "different service")
        events = pairs(run["workers"], True)
        writes, seen = {}, set()
        for i, row in zip(range(-1, 8), run["rows"], strict=True):
            start = max(i, 0) * 8
            require(row["wave"] == i and 0 < row["elapsed_s"] < math.inf, "bad wave")
            for j, job in zip(row["requests"], base["jobs"][start:start+8], strict=True):
                rid = j["request_id"]
                require(rid not in seen and j["output_count"] == 16
                        and 0 < j["ttft_ms"] <= j["latency_ms"] <= row["elapsed_s"] * 1000
                        and all(j[k] == job[k] for k in ("record", "prompt_tokens", "sha256")),
                        "bad response")
                seen.add(rid)
                event = events.pop((rid, "write"), None)
                if not event:
                    continue
                key = job["prefix_sha256"]
                require(i >= 0 and key not in writes and key == event[0]["prefix_sha256"]
                        and entries[key] == originals[key] == event[0]["tokens"], "wrong write")
                writes[key] = j["record"]
        require(not events and writes.keys() == entries.keys() == run["snapshots"].keys(),
                "unaccounted write or read")
        stats = {}
        for key, ranks in run["snapshots"].items():
            require(len(ranks) == 2 and all(len(r["planes"]) == 60 for r in ranks),
                    "incomplete snapshot")
            for r in ranks:
                for dtype in ("torch.float32", "torch.bfloat16"):
                    layers = {p["layer"] for p in r["planes"] if p["dtype"] == dtype}
                    require(layers == {i for i in range(40) if i % 4 != 3}, "wrong GDN layers")
            attn, gdn = [all(r["hashes"][x] == serial[key][i][x] for i, r in enumerate(ranks))
                         for x in (0, 1)]
            stats[str(writes[key])] = dict(attention_exact=attn, gdn_exact=gdn,
                                          recurrent=errors(ranks, "torch.float32"),
                                          convolution=errors(ranks, "torch.bfloat16"))
        report[name] = dict(**timing(run["rows"][1:]), saved=len(entries),
                            attention_exact=sum(s["attention_exact"] for s in stats.values()),
                            gdn_exact=sum(s["gdn_exact"] for s in stats.values()), records=stats)
    common = sorted(report["shared"]["records"].keys() & report["single"]["records"].keys())
    require(bool(common), "no common writes")
    report["common"] = common
    for stream in ("recurrent", "convolution"):
        for name in ("shared", "single"):
            stats = report[name]["records"]
            report[name][stream + "_mean_relative_l2"] = math.fsum(
                stats[k][stream]["relative_l2"] for k in common) / len(common)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="published diagnostic directory")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    folder = args.directory
    base = json.loads(gzip.decompress((folder / "measurements.json.gz").read_bytes()))
    serial = json.loads((folder / "snapshot-digests.json").read_bytes())
    path = folder / "capture.json.gz"
    data = export(args.export, base["jobs"]) if args.export else json.loads(gzip.decompress(path.read_bytes()))
    result = summary(data, base, serial)
    if args.export:
        path.write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))
    print(json.dumps(result, indent=2))
