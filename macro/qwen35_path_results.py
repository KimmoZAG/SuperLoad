"""Line up the observed target row with the actual TP2 scheduler and untraced replays."""

import argparse
import gzip
import json
import re
from pathlib import Path

from macro.qwen35_decode_results import audit, compare, export, snapshot
from macro.qwen35_gdn_results import check_metric
from macro.qwen35_results import read, require


def check_stages(stages, width=False):
    expected = {f"{i}.mlp" for i in range(40)}
    for i in range(4):
        expected.update(f"{i}.{op}" for op in ("input_norm", "post_norm"))
        if i < 3:
            expected.update(f"{i}.{op}" for op in (
                "in_proj_qkvz", "in_proj_ba", "conv_input", "conv_output", "query",
                "key", "value", "g", "beta", "recurrent", "out_proj"))
    optional = {f"{i}.router" for i in range(4)}
    if width:
        optional.update(f"2.{op}" for op in (
            "shared_expert_gate", "shared_expert", "experts", "gate_up_proj", "down_proj"))
    require(expected <= stages.keys() <= expected | optional, "missing or unexpected hook")
    for dtype, shape, h in stages.values():
        require(dtype.startswith("torch.") and shape and min(shape) > 0 and re.fullmatch("[0-9a-f]{64}", h),
                "invalid row signature")


def validate(data, width=False):
    hits, traces = audit(data, path=True, width=width)
    require(len(data["paths"]) == 2, "wrong rank count")
    steps = {s["step"]: s["spans"] for s in data["steps"]}
    events = {}
    for rank, rows in enumerate(data["paths"]):
        for e in rows:
            key = (e["wave"], rank, e["token"])
            require(e["rank"] == rank and key not in events, "wrong or repeated rank")
            check_stages(e["stages"], width)
            events[key] = e
    targets, stages = {}, {}
    for row in data["rows"]:
        if row["phase"] in ("control", "reload"):
            continue
        wave = f'{row["rep"]}.{row["phase"]}'
        target = targets[wave] = row["requests"][0]
        seq = traces[target["request_id"]]
        require(len(seq) == 16 and seq[0][1] == ((153, 0, 112),), "expected target alone")
        for token in (2, 3):
            step, batch, prefills = seq[token - 1]
            ids = [span[0] for span in steps[step]]
            require(batch[0] == (153, 110 + token, 1), "target not decoding first")
            for rank in (0, 1):
                key = wave, rank, token
                require(key in events, "missing path observation")
                e = events.pop(key)
                require(e["requests"] == ids and e["rows"] == sum(n for _, _, n in batch)
                        and e["conv_mode"] == int(not prefills), "wrong observed execution")
                stages[key] = e["stages"]
    require(not events, "unpaired path observation")
    return targets, stages, traces, hits


def target_results(rows, traces, hits):
    groups = {(r["rep"], r["wave"], r["phase"]): r["requests"][0]
              for r in rows if r["phase"] in ("control", "reload")}
    results = []
    for (rep, peer, phase), a in groups.items():
        if phase != "control":
            continue
        b = groups[rep, peer, "reload"]
        ref = groups[rep, None, "control"]
        ta, tb = (traces[j["request_id"]] for j in (a, b))
        if peer is None:
            require(b["request_id"] in hits, "missing isolated read")
        results.append(dict(
            rep=rep, peer=peer, read=b["request_id"] in hits,
            first_difference=compare(a, b, traces), same_scores=a["top"] == b["top"],
            control_vs_alone=compare(ref, a, traces), replay_vs_alone=compare(ref, b, traces),
            control_step=snapshot(ta, 1), replay_step=snapshot(tb, 1)))
    return results


def changed(left, right):
    require(list(left) == list(right), "inconsistent hook order")
    return [k for k, v in left.items() if v != right[k]]


def width_results(data, targets, stages):
    widths = (1, 2, 8, 64, 70, 71, 72, 128, 256, 512, 768, 880, 884, 885, 886, 887, 888, 896, 1024)
    actual, paths, traces, hits = validate(data, width=True)
    require(not hits and len(data["grid"]) == 2, "unexpected read or rank")
    live = {}
    shape = {str(n): [] for n in widths}
    for rank, events in enumerate(data["grid"]):
        seen = set()
        for e in events:
            wave = e["wave"]
            ref = wave[0] + ".alone"
            require(e["rank"] == rank and wave in targets and wave not in seen, "wrong projection wave")
            seen.add(wave)
            j = actual[wave]
            step = traces[j["request_id"]][1]
            require(e["rows"] == sum(n for _, _, n in step[1]), "row count mismatch")
            require([int(k) for k in e["cases"]] == list(widths), "wrong width grid")
            row = paths[wave, rank, 2]
            base = paths[ref, rank, 2]
            require(row["0.input_norm"] == base["0.input_norm"], "different input row")
            require(j["top"][0][0][0] == actual[ref]["top"][0][0][0], "different first pick")
            observed = e["live"]
            require(observed["actual"] == row["0.in_proj_qkvz"][2], "wrong live projection")
            check_metric(observed)
            for width, metric in e["cases"].items():
                require(all(metric[k] == observed[k] for k in ("reference", "count", "dtype", "norm_sq")),
                        "wrong projection reference")
                shape[width].append((check_metric(metric), metric))
            common = stages[wave, rank, 2]
            live[f"{wave}.tp{rank}"] = dict(
                rows=e["rows"], changed=observed["changed"], max_abs=observed["max_abs"],
                singleton_matches_alone=observed["reference"] == base["0.in_proj_qkvz"][2],
                replay_matches_live=observed["actual"] == e["cases"][str(e["rows"])]["actual"],
                same_scores_as_path=j["top"] == targets[wave]["top"],
                matches_prior_path=all(row[k] == v for k, v in common.items()),
                changed_stages=changed(base, row))
        require(seen == targets.keys(), "incomplete width replay")
    grid = {}
    for width, values in shape.items():
        grid[width] = dict(n=len(values), exact=sum(same for same, _ in values),
                           max_abs=max(v["max_abs"] for _, v in values),
                           changed_range=[f(v["changed"] for _, v in values) for f in (min, max)])
    return dict(grid=grid, live=live)


def summary(data, peers):
    audit(peers, probe=True)
    targets, stages, traces, hits = validate(data)
    controls = {f'{r["rep"]}.{r["phase"]}': r["requests"][0] for r in peers["rows"] if "rep" in r}
    report = {}
    for wave, j in targets.items():
        rep, label = wave.split(".")
        other = controls[wave]
        require(j["sha256"] == other["sha256"], "unexpected control input")
        base = f"{rep}.alone"
        different = compare(targets[base], j, traces)
        require(not different or different["token"] >= 3, "different input history")
        comparisons = {}
        for ref in [base, f"0.{label}"] + ([f"{rep}.short_a"] if label == "short_b" else []):
            comparisons[ref] = {
                f"tp{rank}.token{token}": changed(stages[ref, rank, token], stages[wave, rank, token])
                for rank in (0, 1) for token in (2, 3)}
        report[wave] = dict(same_output_as_control=j["output_sha256"] == other["output_sha256"],
                            same_scores_as_control=j["top"] == other["top"],
                            split_at=different and different["token"], changed=comparisons)
    return dict(paths=report, target=target_results(data["rows"], traces, hits),
                projection=width_results(data["width"], targets, stages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("peers", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export:
        root = args.export
        data = export(root, "path", json.loads((root / "frozen.json").read_bytes()), path=True)
        data["paths"] = [read(root / f"path.path{i}.jsonl") for i in (0, 1)]
        extra = export(root, "width", data["manifest"], path=True)
        extra["paths"] = [read(root / f"width.path{i}.jsonl") for i in (0, 1)]
        extra["grid"] = [read(root / f"width.width{i}.jsonl") for i in (0, 1)]
        data["width"] = extra
    else:
        data = json.loads(gzip.decompress(args.archive.read_bytes()))
    report = summary(data, json.loads(gzip.decompress(args.peers.read_bytes())))
    if args.export:
        args.archive.write_bytes(gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0))
    print(json.dumps(report, indent=2))
