"""Replay the TP2 contiguous allocator and compare it with the capacity-only model."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

PLUGIN = "7b87f6dd336c0480e380a3e5c8ca1eaa8c4da700"
TRACE = "07cedc9ed8aff301994ac68ed4aede8123b7603673575eeba9dd677de663db17"
CAPACITY, BUDGET, FILL = 8192, 65536, 129
ADMISSIONS = ("always", "second_touch", "adaptive")
CASES = [("append", 0, 0)] + [
    (p, n, low) for p in ("fifo", "lru")
    for n, low in [(0, 0)] + [(mib, level) for mib in (131, 256, 1024) for level in (0, 131)]
]
ROOT = Path(__file__).with_name("diagnostics") / "qwen35-online-20261222"


class Prompt:
    """Use the lossless anonymous prefix IDs from prepare() instead of raw tokens."""

    def __init__(self, n, keys):
        self.n = n
        self.keys = dict(keys)

    def __len__(self):
        return self.n


def run(plan, admission, policy, target, low):
    from superload.benchmark.eviction import DEFAULT_COSTS
    from superload.integrations.dynamic import DynamicConfig, DynamicIndex

    req = SimpleNamespace(cache_salt=None, mm_features=[], prompt_embeds=None,
                          num_preemptions=0, lora_request=None)
    written = hits = tokens = writes = scored = 0
    with tempfile.TemporaryDirectory() as directory:
        cfg = DynamicConfig(dict(path=directory, dynamic_store_mib=CAPACITY,
                                 write_min_tokens=4096, snapshot_stride=128,
                                 admission=admission, eviction=policy, async_reclaim_mib=target,
                                 reclaim_low_mib=low),
                            "offline")
        with closing(DynamicIndex(cfg)) as index:
            # No rank files, data or persistence latency in a placement experiment.
            index._commit = lambda entries: None
            for pos, prompt in enumerate(plan):
                if prompt is None:
                    continue
                scored += pos >= FILL
                req.prompt_token_ids = prompt
                if index.history:
                    req._superload_reused = index.history.observe(prompt)
                match = index.match(prompt)
                if match and DEFAULT_COSTS.estimate(match[1], 0).reload:
                    if index.pool:
                        index.pool.pin(pos, match[0])
                        index.pool.complete([pos])
                    if pos >= FILL:
                        hits += 1
                        tokens += match[1]
                    continue
                if not cfg.may_write(req, index):
                    continue
                end = cfg.boundary(len(prompt))
                if written + DEFAULT_COSTS.estimate(end, 0).pages > BUDGET:
                    continue
                entry = index.reserve(prompt, end)
                if index.reclaiming is not None:
                    # Allow one skipped write per retirement, no extra scheduling lag.
                    index.reclaiming[0].result()
                    index.poll_reclaim()
                if entry is None:
                    continue
                index.publish((0, 1), (entry,))
                if index.reclaiming is not None:
                    index.reclaiming[0].result()
                    index.poll_reclaim()
                written += entry.blocks
                writes += 1
                cursor = 0
                for e in sorted(index.entries.values(), key=lambda e: e.first_page):
                    if e.first_page < cursor or e.first_page + e.blocks > CAPACITY:
                        raise ValueError("overlapping or out-of-bounds placement")
                    cursor = e.first_page + e.blocks
            return dict(scored=scored, reads=hits, tokens=tokens, writes=writes, written_mib=written,
                        resident_mib=index.pages, reclaimed_mib=index.pool.reclaimed if index.pool else 0,
                        evictions=index.pool.evictions if index.pool else 0, skips=index.reclaim_skips,
                        early=index.early_reclaims)


def worker(archive, trace):
    sys.path.insert(0, archive)
    from superload.benchmark.eviction import prepare, replay
    from superload.integrations import dynamic

    data = Path(trace).read_bytes()
    if hashlib.sha256(data).hexdigest() != TRACE:
        raise ValueError("unexpected Trace A digest")
    rows = prepare([json.loads(row) for row in data.splitlines()], stride=128)
    prompts = [Prompt(*row) if row else None for row in rows]
    # In this isolated subprocess only. Each ID includes all previous blocks.
    dynamic.prefix_key = lambda prompt, length: prompt.keys[length]
    results, ideal = {}, {}
    for admission in ADMISSIONS:
        for policy, target, low in CASES:
            key = f"{admission}/{policy}"
            if target == 0:
                ref = replay(rows, admission, policy, capacity=CAPACITY, budget=BUDGET, fill=FILL)
                ideal[key] = {k: ref["steady"][k] for k in ("reads", "tokens")}
            results[f"{key}/{target}/{low}"] = run(prompts, admission, policy, target, low)
    return dict(plugin=PLUGIN, trace=TRACE, rows=len(rows), capacity_mib=CAPACITY,
                budget_mib=BUDGET, ideal=ideal, observed=results)


def rebuild(plugin, trace):
    with tempfile.TemporaryDirectory() as work:
        archive = Path(work).resolve() / "plugin.zip"
        subprocess.run(["git", "-C", str(plugin), "archive", "--format=zip", "-o", str(archive),
                        PLUGIN, "superload"], check=True)
        return json.loads(subprocess.check_output([
            sys.executable, "-I", "-B", "-c",
            "import sys,runpy,json; m=runpy.run_path(sys.argv[1]); "
            "print(json.dumps(m['worker'](*sys.argv[2:])))",
            str(Path(__file__).resolve()), str(archive), str(trace.resolve())], cwd=work))


def validate(data):
    if (data["plugin"], data["trace"], data["rows"], data["capacity_mib"], data["budget_mib"]) != (
            PLUGIN, TRACE, 43058, CAPACITY, BUDGET):
        raise ValueError("unexpected replay sources")
    previous = json.loads((ROOT.parent / "qwen35-capacity-20261222" / "projections.json").read_bytes())
    reference, = [row for row in previous["projections"] if
                  (row["capacity_mib"], row["write_budget_mib"], row["read_mib_s"]) == (CAPACITY, BUDGET, 400)]
    expected = {f"{a}/{p}": {key: reference["arms"][f"{a}/{p}"]["steady"][key]
                              for key in ("reads", "tokens")}
                for a in ADMISSIONS for p in ("append", "fifo", "lru")}
    if data["ideal"] != expected:
        raise ValueError("different reference")
    if set(data["observed"]) != {f"{a}/{p}/{n}/{low}" for a in ADMISSIONS for p, n, low in CASES}:
        raise ValueError("incomplete matrix")
    for name, row in data["observed"].items():
        a, p, n, low = name.split("/")
        if any(type(v) is not int or v < 0 for v in row.values()):
            raise ValueError("invalid counter")
        if (row["scored"] != 42114 or row["reads"] + row["writes"] + row["skips"] > 42240
                or row["reads"] > row["scored"]
                or not 4096 * row["reads"] <= row["tokens"] <= 10240 * row["reads"]
                or row["tokens"] % 2048):
            raise ValueError("invalid request counters")
        if (row["resident_mib"] > CAPACITY or row["written_mib"] > BUDGET
                or row["written_mib"] != row["resident_mib"] + row["reclaimed_mib"]
                or not 71 * row["writes"] <= row["written_mib"] <= 131 * row["writes"]
                or not 71 * row["evictions"] <= row["reclaimed_mib"] <= 131 * row["evictions"]):
            raise ValueError("unbalanced storage")
        if ((n == "0" and row["skips"]) or (low == "0" and row["early"])
                or row["early"] + row["skips"] > row["evictions"]):
            raise ValueError("invalid async counters")
        if p == "append" and (row["evictions"] or any(row[k] != v for k, v in expected[f"{a}/{p}"].items())):
            raise ValueError("append control changed")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plugin", type=Path)
    cli.add_argument("--trace", type=Path)
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()
    if bool(args.plugin) != bool(args.trace) or args.export and not args.plugin:
        cli.error("fresh runs require --plugin and --trace")
    if args.plugin:
        fresh = rebuild(args.plugin, args.trace)
        validate(fresh)
        if args.export:
            with args.export.open("x", encoding="utf-8") as file:
                json.dump(fresh, file, indent=2)
                file.write("\n")
            return
    data = json.loads((ROOT / "placements.json").read_bytes())
    validate(data)
    if args.plugin and fresh != data:
        raise ValueError("fresh replay differs from archive")
    for name, row in data["observed"].items():
        print(name, row["reads"], row["tokens"], row["written_mib"], row["skips"], row["early"])


if __name__ == "__main__":
    main()
