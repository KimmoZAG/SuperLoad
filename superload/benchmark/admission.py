"""Offline accounting for two-rank SuperLoad dynamic admission experiments."""

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from ..integrations.dynamic import BLOCK, DynamicConfig, payload_bytes
from ..integrations.hybrid import PAGE, pages_for

ARMS = ("bypass", "always", "second_touch")
PHASES = ("fill", "steady")


def _number(value, name, *, integer=False):
    valid = type(value) is int if integer else type(value) in (int, float) and math.isfinite(value)
    if not valid or value < 0:
        raise ValueError(f"invalid {name}")
    return value


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("expected a lowercase SHA-256 digest")
    return value


def _p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1] if values else None


def _index(rows):
    result = {}
    for row in rows:
        key = row["request_id"]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError("missing or duplicate request ID")
        result[key] = row
    return result


def _events(events, requests, stride):
    pairs = defaultdict(dict)
    for event in events:
        key, rank = event["request_id"], event["rank"]
        if key not in requests or type(rank) is not int or rank not in (0, 1) or rank in pairs[key]:
            raise ValueError("unmatched or duplicate rank event")
        kind = event["event"]
        if kind not in ("read", "write"):
            raise ValueError("unknown transfer")
        length = _number(event["tokens"], "tokens", integer=True)
        if not length or length != DynamicConfig.boundary_for(length, stride):
            raise ValueError("invalid snapshot boundary")
        size = payload_bytes(length)
        if event["payload_bytes"] != size or event["bytes"] != pages_for(size) * PAGE:
            raise ValueError("invalid snapshot size")
        field = "write_ms" if kind == "write" else "ready_ms"
        _number(event[field], field)
        pairs[key][rank] = event
    for pair in pairs.values():
        if len(pair) != 2 or any(pair[0][k] != pair[1][k] for k in ("event", "tokens")):
            raise ValueError("incomplete or divergent TP2 transfer")
    return pairs


def _recycled_history(rank, order, pairs):
    """Track complete snapshots by offset and producer, including partial overwrites."""
    live = {}
    history = {}
    for key in order:
        event = pairs[key][rank]
        start = event["snapshot_page"]
        end = start + event["bytes"] // PAGE
        if event["event"] == "write":
            replaced = {offset for offset, (stop, _, _) in live.items()
                        if offset < end and start < stop}
            history[key] = frozenset(live.pop(offset)[2] for offset in replaced)
            live[start] = (end, event["tokens"], key)
        else:
            if start not in live or live[start][:2] != (end, event["tokens"]):
                raise ValueError("read without an intact earlier write")
            history[key] = live[start][2]
    return history


def _check_write_order(events, requests, pairs, capacity, recycled=False):
    # Each worker logs its write before acknowledging it to the scheduler.
    # The two logs have independent clocks and may be concatenated either way.
    ranks = ([], [])
    for event in events:
        log = ranks[event["rank"]]
        key = event["request_id"]
        if log and requests[log[-1]]["phase"] == "steady" and requests[key]["phase"] == "fill":
            raise ValueError("invalid phase order in rank log")
        log.append(key)

    addressed = any("snapshot_page" in e for e in events)
    if recycled and events and not addressed:
        raise ValueError("recycled logs require snapshot pages")
    if addressed:
        spans = []
        for pair in pairs.values():
            for event in pair.values():
                page = event.get("snapshot_page")
                if type(page) is not int or page < 0 or page + event["bytes"] // PAGE > capacity:
                    raise ValueError("missing or invalid snapshot page")
            if pair[0]["snapshot_page"] != pair[1]["snapshot_page"]:
                raise ValueError("divergent snapshot page")
            if pair[0]["event"] == "write":
                start = pair[0]["snapshot_page"]
                spans.append((start, start + pair[0]["bytes"] // PAGE))
        if recycled:
            if _recycled_history(0, ranks[0], pairs) != _recycled_history(1, ranks[1], pairs):
                raise ValueError("different TP2 overwrite or producer history")
            return "latest_snapshot_page"
        spans.sort()
        if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
            raise ValueError("overlapping append-only snapshot writes")

    # Scan rank 0 in order. Among writes already seen for this extent, at
    # least one must also precede the read on rank 1, for the same request ID.
    position = {key: i for i, key in enumerate(ranks[1])}
    earliest = {}
    for key in ranks[0]:
        event = pairs[key][0]
        extent = (event["tokens"], event.get("snapshot_page"))
        if event["event"] == "write":
            earliest[extent] = min(position[key], earliest.get(extent, math.inf))
        elif earliest.get(extent, math.inf) >= position[key]:
            raise ValueError("read without a matching earlier write on both ranks")
    return "snapshot_page" if addressed else ("length_only" if events else "no_events")


def compare(runs):
    """Compare completed, single-transfer text requests from initially empty stores."""
    arms = ARMS + (("adaptive",) if "adaptive" in runs else ())
    if set(runs) != set(arms):
        raise ValueError("expected bypass, always, second_touch and optional adaptive")
    result = {}
    baseline = None
    for arm in arms:
        run = runs[arm]
        if run["policy"] != arm:
            raise ValueError("policy differs from arm")
        config = run["common"]
        stride = config["snapshot_stride"]
        capacity = _number(config["dynamic_store_mib"], "capacity", integer=True)
        if (
            not capacity
            or type(stride) is not int
            or stride not in (128, 256, 512, 1024, BLOCK)
            or not isinstance(config["model"], str)
            or not config["model"].strip()
        ):
            raise ValueError("invalid store configuration")
        requests = _index(run["requests"])
        if arm == "bypass":
            control = requests
        schedule = {}
        for key, row in requests.items():
            arrival = _number(row["arrival_ms"], "arrival_ms")
            ttft = _number(row["ttft_ms"], "ttft_ms")
            end = _number(row["finish_ms"], "finish_ms")
            if (
                row["phase"] not in PHASES
                or end <= arrival
                or end < arrival + ttft
                or not _number(row["output_tokens"], "output_tokens", integer=True)
            ):
                raise ValueError("expected completed requests with phase-local times")
            schedule[key] = (row["phase"], arrival, _digest(row["input_sha256"]))
            _digest(row["output_sha256"])
        if baseline is None:
            baseline = config, schedule
        elif baseline != (config, schedule):
            raise ValueError("configuration, input or scheduled arrival differs across arms")
        pairs = _events(run["events"], requests, stride)
        if arm == "bypass" and pairs:
            raise ValueError("bypass contains transfers")
        eviction = config.get("eviction", "append")
        if eviction not in ("append", "fifo", "lru"):
            raise ValueError("unknown eviction policy")
        verification = _check_write_order(run["events"], requests, pairs, capacity, eviction != "append")
        written = sum(pair[0]["bytes"] for pair in pairs.values() if pair[0]["event"] == "write")
        if eviction == "append" and written > capacity * PAGE:
            raise ValueError("writes exceed per-rank capacity")
        if "write_budget_mib" in config:
            limit = _number(config["write_budget_mib"], "write budget", integer=True)
            if written > limit * PAGE:
                raise ValueError("writes exceed cumulative per-rank write budget")
        result[arm] = {}
        for phase in PHASES:
            ids = [k for k, row in requests.items() if row["phase"] == phase]
            if not ids:
                raise ValueError(f"empty phase: {phase}")
            rows = [requests[k] for k in ids]
            elapsed = max(r["finish_ms"] for r in rows) - min(r["arrival_ms"] for r in rows)
            transfers = [pairs[k] for k in ids if k in pairs]
            reads = [p for p in transfers if p[0]["event"] == "read"]
            writes = [p for p in transfers if p[0]["event"] == "write"]
            result[arm][phase] = {
                "write_order_check": verification,
                "requests": len(ids),
                "hits": len(reads),
                "writes": len(writes),
                "write_bytes_tp2": sum(e["bytes"] for p in writes for e in p.values()),
                "write_ms_p95": _p95([max(e["write_ms"] for e in p.values()) for p in writes]),
                "ready_ms_p95": _p95([max(e["ready_ms"] for e in p.values()) for p in reads]),
                "ttft_ms_p95": _p95([r["ttft_ms"] for r in rows]),
                "output_tokens_per_s": sum(r["output_tokens"] for r in rows) * 1000 / elapsed,
                "mismatches": sorted(
                    k
                    for k in ids
                    if any(
                        requests[k][field] != control[k][field]
                        for field in ("output_sha256", "output_tokens")
                    )
                ),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    runs, sources = {}, {}
    arms = ARMS + (("adaptive",) if (root / "adaptive").exists() else ())
    for arm in arms:

        def read(name, arm=arm):
            path = Path(arm) / name
            raw = (root / path).read_bytes()
            sources[path.as_posix()] = hashlib.sha256(raw).hexdigest()
            return raw.decode("utf-8")

        run = json.loads(read("run.json"))
        run["events"] = []
        for rank in (0, 1):
            for line in read(f"stats.rank{rank}.jsonl").splitlines():
                event = json.loads(line)
                if event["rank"] != rank:
                    raise ValueError("rank differs from stats file")
                run["events"].append(event)
        runs[arm] = run
    print(json.dumps({"sha256": sources, "results": compare(runs)}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
