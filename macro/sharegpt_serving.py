"""Replay consecutive ShareGPT sessions with natural-length model responses."""

import argparse
import asyncio
import hashlib
from importlib.metadata import version
import json
import random
import time
from collections import Counter
from itertools import islice
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile

from macro import libra as libra_benchmark
from macro import strata as strata_benchmark
from macro.serving_engine import GQA_NZ_LAYOUT, QWEN3_NZ_GRAPH_SIZES, QWEN3_NZ_WORKER, resolved_engine_config
from superload.cli import positive, write_json
from superload.integrations.nz_stripes import (
    DEFAULT_NATIVE_PREFIX_WAIT_MS, HALF_PAGE_REUSE_MODES, NZ_REUSE_MODES, NZ_STRIPE_TOKENS,
)
from superload.integrations.prefix_store import PrefixStore, prefix_key
from superload.integrations.reload_config import RELOAD_OPTION_NAMES, reload_scheduler_options
from superload.runtime import ReadChunkPolicy
from superload.schemes.libra import IMPLEMENTATION as LIBRA_IMPLEMENTATION, RELOAD_BUFFERS


BLOCK_SIZE = NZ_STRIPE_TOKENS
PUBLISHED_RESULTS = Path(__file__).resolve().parent / "results" / "deepseek-v2-lite+bailian-to-c"
SERVING_METHODS = ("fifo", "chunk-rr", "bidaw", "strata-io", "libra", "superload")
SUPERLOAD_CHUNK_PAGES = 8
SUPERLOAD_MIN_CHUNK_PAGES = 2
SHORT_RELOAD_PAGES = 4
SUPERLOAD_SHORT_CHUNK_PAGES = SHORT_RELOAD_PAGES
ROLES = {"human": "user", "gpt": "assistant", "system": "system",
         "user": "user", "assistant": "assistant", "tool": "tool"}


# Match the 84-page host staging budget across reload policies.
# Entries specify policy, chunk pages, slot capacity, and slot count.
CONNECTOR_COMPARISON = {
    "bidaw": ("disk-hrrn", 84, 84, 1),
    "strata-io": ("strata", 84, 84, 1),
    "libra": ("fifo", 4, 42, RELOAD_BUFFERS),
    "superload": ("superload", 2, 28, 3),
    "fifo": ("fifo", 2, 28, 3),
    "chunk-rr": ("chunk-rr", 2, 28, 3),
}


_CONNECTOR_ENGINE_OPTIONS = {
    "device_prefix_cache": "device_prefix_cache", "qwen3_gqa_nz": "qwen3_gqa_nz",
    "allow_async_mla_nz": "async_mla_nz", "nz_prefix_reuse": "nz_prefix_reuse",
    "nz_prefix_wait_ms": "nz_prefix_wait_ms", "nz_canonical_pages": "nz_canonical_pages",
    "trace_reload": "trace_reload", "prefill_coalesce_ms": "prefill_coalesce_ms",
    "prefill_coalesce_seqs": "prefill_coalesce_seqs",
}
_REPLAY_CONNECTOR_OPTIONS = RELOAD_OPTION_NAMES | _CONNECTOR_ENGINE_OPTIONS.keys() | {
    "path", "mode", "stats_path", "indexed_prefixes", "nz_prefix_tokens", "early_completion",
}


def replay_connector_config(args):
    options = {}
    if args.kv_connector_extra_config is not None:
        config = json.loads(args.kv_connector_extra_config.read_bytes())
        if isinstance(config, dict):
            config = config.get("kv_connector_extra_config", config)
        if not isinstance(config, dict):
            raise ValueError("kv_connector_extra_config must be a JSON object")
        if unknown := config.keys() - _REPLAY_CONNECTOR_OPTIONS:
            raise ValueError(f"unsupported shared connector options: {', '.join(sorted(unknown))}")
        options.update(config)
    if args.read_chunk_policy is not None:
        if "read_chunk_policy" in options:
            raise ValueError("set read_chunk_policy in the shared file or pass --read-chunk-policy")
        raw = json.loads(args.read_chunk_policy.read_bytes())
        if isinstance(raw, dict):
            raw = raw.get("frozen_config", raw)
        options["read_chunk_policy"] = ReadChunkPolicy.from_config(raw).to_config()
    if options.get("mode", "load") != "load" or options.get("policy", "superload") != "superload":
        raise ValueError("shared connector configuration requires load mode and the SuperLoad policy")
    for key, attr in _CONNECTOR_ENGINE_OPTIONS.items():
        if key in options:
            setattr(args, attr, options[key])
    if "allow_async_mla_nz" in options:
        if type(options["allow_async_mla_nz"]) is not bool or not args.mla_nz:
            raise ValueError("allow_async_mla_nz requires a boolean value and --mla-nz")
        args.sync_scheduling = not args.async_mla_nz
    if "early_completion" in options:
        mailbox = options["early_completion"]
        if mailbox is not None and (not isinstance(mailbox, str) or not mailbox):
            raise ValueError("early_completion must be a mailbox name or null")
        args.early_mla_completion = mailbox is not None
    if args.nz_prefix_reuse not in NZ_REUSE_MODES:
        raise ValueError("invalid nz_prefix_reuse mode")
    if options.get("read_chunk_policy") is not None:
        policy = ReadChunkPolicy.from_config(options["read_chunk_policy"])
        options["read_chunk_policy"] = policy.to_config()
        options.setdefault("chunk_pages", args.chunk_pages or policy.candidates[-1])
        options.setdefault("read_workers", args.read_workers or policy.read_workers)
        reload_scheduler_options({
            "min_chunk_pages": args.min_chunk_pages, "first_chunk_pages": args.first_chunk_pages,
            "tail_chunk_pages": args.tail_chunk_pages, **options,
        })
    return options


def read_conversations(path):
    """Stream the ShareGPT JSON array without materializing the dataset."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as source:
        buffer = source.read(1 << 20).lstrip()
        if not buffer.startswith("["):
            raise ValueError("expected a ShareGPT JSON array")
        buffer = buffer[1:]
        while True:
            buffer = buffer.lstrip(" \r\n\t,")
            if buffer.startswith("]"):
                return
            try:
                conversation, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                chunk = source.read(1 << 20)
                if not chunk:
                    raise ValueError("incomplete ShareGPT JSON array")
                buffer += chunk
            else:
                yield conversation
                buffer = buffer[end:]


def build_plan(dataset, model, session_count, session_rate, think_ms, max_context, max_output, seed):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    rng = random.Random(seed)
    sessions = []
    seed_prompts = {}
    arrival_ms = 0.0
    prompt_limit = max_context - max_output
    for i, row in enumerate(islice(read_conversations(dataset), session_count)):
        history = []
        requests = []
        for turn, message in enumerate(row["conversations"]):
            role = ROLES[message["from"]]
            content = message["value"]
            if role == "user":
                prefix = tokenizer.apply_chat_template(history, tokenize=True, return_dict=False) if history else []
                prompt = tokenizer.apply_chat_template(
                    [*history, {"role": role, "content": content}], tokenize=True, return_dict=False,
                    add_generation_prompt=True)
                common = 0
                for former, current in zip(prefix, prompt):
                    if former != current:
                        break
                    common += 1
                trimmed = max(0, len(prompt) - prompt_limit)
                prompt = prompt[trimmed:]
                blocks = max(0, common - trimmed) // BLOCK_SIZE
                if blocks:
                    length = blocks * BLOCK_SIZE
                    key = prefix_key(prompt, length)
                    seed_prompts.setdefault(key, {"blocks": blocks, "token_ids": prompt[:length + 1]})
                requests.append({"id": f"s{i}-t{turn}", "token_ids": prompt, "blocks": blocks,
                                 "trimmed_tokens": trimmed})
            history.append({"role": role, "content": content})
        sessions.append({"record": i, "conversation": row["id"], "arrival_ms": arrival_ms, "requests": requests})
        arrival_ms += 1000 * rng.expovariate(session_rate)
    if len(sessions) != session_count or not seed_prompts:
        raise ValueError("ShareGPT segment must contain the expected sessions and reusable histories")
    return {"model": model, "dataset": dataset.name, "block_size": BLOCK_SIZE, "seed": seed,
            "session_rate": session_rate, "think_ms": think_ms, "max_context": max_context,
            "max_output": max_output, "sessions": sessions, "seed_prompts": list(seed_prompts.values())}


def cache_settings(method, store, budget, *, disk_hrrn_only=False, superload_cache="parity", warmup_sessions=(),
                   native_aliases=None):
    # Use only the snapshot's physical extent order, without replay timing or outcomes.
    extents = sorted(store.entries.values(), key=lambda entry: entry.first_page)
    available = [(page, page + 1) for extent in extents
                 for page in range(extent.first_page + 1, extent.first_page + extent.blocks - 1, 2)]
    count = min(len(available), budget)
    if not count:
        raise ValueError("expected at least one parity pair in the snapshot")
    if method == "bidaw" and not disk_hrrn_only:
        return {"bidaw_cache_pages": count}
    pairs = [available[i * len(available) // count] for i in range(count)]
    if method == "superload" and superload_cache == "parity":
        return {"parity_pairs": pairs, "parity_xor": "numpy", "anchor_ttl_ms": 50,
                "parity_reuse_staging": True, "parity_keep_for_pending": True}
    if method == "strata-io":
        return {"strata_cache_pages": count}
    cached = [second for _, second in pairs]
    if native_aliases is not None:
        cached = list(dict.fromkeys(native_aliases.get(page, page) for page in cached))
        fallback = (page for page in range(store.pages) if page not in native_aliases and page not in cached)
        cached.extend(list(islice(fallback, count - len(cached))))
    if not warmup_sessions:
        return {"cached_pages": list(dict.fromkeys(cached))[:count]}

    demand = Counter()
    for session in warmup_sessions:
        for request in session["requests"]:
            extent = store.match(request["token_ids"])
            if extent is not None:
                pages = range(extent.first_page, extent.first_page + extent.blocks)
                demand.update(pages if native_aliases is None else (native_aliases.get(page, page) for page in pages))
    hottest = sorted(demand, key=lambda page: (-demand[page], page))[:count]
    return {"cached_pages": list(dict.fromkeys(hottest + cached))[:count], "host_cache_seed": "warmup_frequency"}


def public_plan(plan):
    return {key: value for key, value in plan.items() if key not in ("seed_prompts", "sessions")} | {
        "seed_prefixes": len(plan["seed_prompts"]),
        "seed_pages": sum(item["blocks"] for item in plan["seed_prompts"]),
        "sessions": [{**session, "requests": [
            {key: value for key, value in item.items() if key != "token_ids"}
            | {"prompt_tokens": len(item["token_ids"])} for item in session["requests"]]}
            for session in plan["sessions"]],
    }


async def generate(engine, params, job, request_id, start_ns, arrival_ms, *, trace=False):
    target = start_ns + arrival_ms * 1_000_000
    await asyncio.sleep(max(0, target - time.perf_counter_ns()) / 1e9)
    submitted = time.perf_counter_ns()
    first = 0
    tokens = []
    token_ms = []
    cached = None
    async for output in engine.generate({"prompt_token_ids": job["token_ids"]}, params, request_id):
        produced = output.outputs[0].token_ids
        if produced:
            emitted = time.perf_counter_ns()
            if not first:
                first = emitted
            tokens.extend(produced)
            token_ms.extend([(emitted - submitted) / 1e6] * len(produced))
        if output.num_cached_tokens is not None:
            cached = output.num_cached_tokens
    finished = time.perf_counter_ns()
    if not first:
        raise RuntimeError(f"{request_id} produced no tokens")
    row = {"request_id": request_id, "blocks": job["blocks"], "cached_tokens": cached,
            "planned_arrival_ms": arrival_ms, "arrival_ms": (submitted - start_ns) / 1e6,
            "ttft_ms": (first - submitted) / 1e6, "finished_ms": (finished - start_ns) / 1e6,
            "output_tokens": len(tokens), "first_token_id": tokens[0],
            "token_ms": token_ms,
            "output_sha256": hashlib.sha256(str(tokens).encode("ascii")).hexdigest()}
    if trace:
        row.update(client_submitted_ns=submitted, first_token_ns=first)
    return row


async def reset_hbm_prefix_cache(engine):
    for _ in range(50):
        if await engine.reset_prefix_cache(reset_connector=False):
            return
        await asyncio.sleep(0.02)
    raise RuntimeError("HBM prefix cache still has live references after warmup")


def split_warmup(plan, count):
    sessions = plan["sessions"]
    if plan.get("arrival_mode") == "trace":
        count_total = sum(len(session["requests"]) for session in sessions)
        if not 0 < count < count_total:
            raise ValueError("warm-up must leave at least one request for measurement")
        boundary = next(job["arrival_ms"] for session in sessions for job in session["requests"]
                        if job["trace_ordinal"] == count)
        boundary = plan.get("trace_timed_origin_ms", boundary)
        warm, measured = [], []
        for session in sessions:
            before = [job for job in session["requests"] if job["trace_ordinal"] < count]
            after = [{**job, "arrival_ms": job["arrival_ms"] - boundary} for job in session["requests"]
                     if job["trace_ordinal"] >= count]
            if before:
                warm.append({**session, "requests": before})
            if after:
                measured.append({**session, "requests": after})
        return warm, measured
    think = plan["think_ms"]
    # Fix cohort membership before observing any system's response times.
    order = sorted((session["arrival_ms"] + turn * think, index)
                   for index, session in enumerate(sessions)
                   for turn in range(len(session["requests"])))
    if not 0 < count < len(order):
        raise ValueError("warm-up must leave at least one request for measurement")
    warm_counts = Counter(index for _, index in order[:count])
    boundary, _ = order[count]
    warm, measured = [], []
    for index, session in enumerate(sessions):
        requests = session["requests"]
        split = warm_counts[index]
        if split:
            warm.append({**session, "requests": requests[:split]})
        if split < len(requests):
            measured.append({**session, "requests": requests[split:],
                             "arrival_ms": max(0, session["arrival_ms"] - boundary)})
    return warm, measured


async def replay(engine, params, plan, sessions, label, *, bidaw=False, start=None, trace=False,
                 on_request_done=None):
    if start is None:
        start = time.perf_counter_ns()

    by_timestamp = plan.get("arrival_mode") == "trace"
    if by_timestamp:
        sessions = [{**session, "arrival_ms": job["arrival_ms"], "requests": [job]}
                    for session in sessions for job in session["requests"]]

    async def session_requests(session):
        rows = []
        arrival = session["arrival_ms"]
        session_params = params
        if bidaw or by_timestamp:
            session_params = params.clone()
        if bidaw:
            session_params.extra_args = {**(params.extra_args or {}),
                                         "bidaw_session_id": f"{label}-s{session['record']}"}
        for request in session["requests"]:
            if by_timestamp:
                session_params.max_tokens = request["output_tokens"]
                session_params.ignore_eos = True
            row = await generate(engine, session_params, request, f"{label}-{request['id']}", start, arrival,
                                 trace=trace)
            if by_timestamp and row["output_tokens"] != request["output_tokens"]:
                raise ValueError(f"{request['id']} did not emit the prescribed trace length")
            row.update(case_id=request["id"], session=session["record"], prompt_tokens=len(request["token_ids"]))
            rows.append(row)
            if on_request_done is not None:
                on_request_done(row)
            arrival = (time.perf_counter_ns() - start) / 1e6 + plan["think_ms"]
        return rows

    groups = await asyncio.gather(*(session_requests(session) for session in sessions))
    return [row for group in groups for row in group]


def read_events(path, *, track_retries=False):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    events = {}
    for row in rows:
        request_id = row["request_id"]
        previous = events.get(request_id)
        if previous is None:
            events[request_id] = row
        elif previous.get("implementation") == row.get("implementation") == "strata":
            for field in ("blocks", "bytes", "storage_bytes", "cached_pages", "recovered_pages",
                          "host_cache_ns", "read_calls", "disk_ns", "upload_ns", "verified_device_bytes"):
                if field in row:
                    previous[field] = previous.get(field, 0) + row[field]
            previous["ready_ms"] = max(previous["ready_ms"], row["ready_ms"])
            previous["strata_decode_overlap"] |= row["strata_decode_overlap"]
        elif track_retries:
            previous.setdefault("retries", []).append(row)
        else:
            raise ValueError(f"duplicate request IDs in {path.name}")
    if track_retries:
        for row in events.values():
            if "retries" in row:
                stamp = "reload_submitted_ns" if "reload_submitted_ns" in row else "early_report_ns"
                if stamp in row:
                    ordered = [row, *row["retries"]]
                    times = [event[stamp] for event in ordered]
                    if any(second <= first for first, second in zip(times, times[1:])):
                        raise ValueError(f"unordered reload retries in {path.name}")
    return events


def load_event(events, request_id, *, optional=False):
    matches = [event for key, event in events.items() if key == request_id or key.startswith(request_id + "-")]
    if not matches and optional:
        return None
    if len(matches) != 1:
        raise ValueError(f"{request_id} must have exactly one connector completion")
    return matches[0]


def strata_event(events, request_id):
    matches = [event for key, event in events.items() if key == request_id or key.startswith(request_id + "-")]
    if not matches:
        return None
    if len(matches) != 1 or matches[0].get("implementation") != "strata":
        raise ValueError(f"{request_id} has inconsistent Strata telemetry")
    return matches[0]


def attach_loads(rows, events, configs, store, verify=False, *, strata=False, device_prefix_cache=False,
                 nz_prefix_reload=False):
    by_case = {job["id"]: job for session in configs for job in session["requests"]}
    for row in rows:
        job = by_case[row["case_id"]]
        extent = store.match(job["token_ids"])
        blocks = extent.blocks if extent else 0
        amount = blocks * store.page_bytes
        row.update(blocks=blocks, kv_bytes=amount, storage_bytes=0, recovered_pages=0, cached_pages=0,
                   kv_ready_ms=None)
        if nz_prefix_reload:
            row.update(hbm_prefix_bytes=0, shared_prefix_bytes=0, host_suffix_bytes=0,
                       hbm_prefix_copy_ns=0, transferred_bytes=0)
        if strata:
            strata_benchmark.attach_strata_load(
                row, strata_event(events, row["request_id"]), store.page_bytes, verify=verify)
            continue
        if blocks:
            event = load_event(events, row["request_id"], optional=device_prefix_cache)
            if event is None:
                row["reloaded_blocks"] = 0
                continue
            _attach_reload_attempt(row, event, blocks, store.page_bytes, verify, device_prefix_cache)
            retries = event.get("retries")
            if not retries:
                continue
            # A retry after preemption adds I/O but does not contribute to the first-token timeline.
            for retry in retries:
                attempt = {"request_id": row["request_id"], "hbm_prefix_bytes": 0}
                _attach_reload_attempt(attempt, retry, blocks, store.page_bytes, verify, device_prefix_cache)
            row["reload_attempts"] = 1 + len(retries)
            row["reload_retry_bytes"] = sum(retry["bytes"] for retry in retries)
            for field in ("storage_bytes", "cached_pages", "recovered_pages", "host_cache_ns", "read_calls",
                          "disk_ns", "upload_ns", "transferred_bytes", "hbm_prefix_bytes", "shared_prefix_bytes",
                          "host_suffix_bytes", "hbm_prefix_copy_ns", "staging_payload_bytes", "host_pool_read_bytes"):
                if field in row:
                    source = "bytes" if field == "transferred_bytes" else field
                    row[field] += sum(attempt.get(source, 0) for attempt in retries)
            if "staging_peak_bytes" in row:
                row["staging_peak_bytes"] = max(attempt["staging_peak_bytes"] for attempt in (event, *retries))
            if "host_pool_peak_bytes" in row:
                row["host_pool_peak_bytes"] = max(attempt["host_pool_peak_bytes"] for attempt in (event, *retries))


def _attach_reload_attempt(row, event, blocks, page_bytes, verify, device_prefix_cache):
    amount = blocks * page_bytes
    if device_prefix_cache:
        reloaded = event["blocks"]
        if not 0 < reloaded <= blocks:
            raise RuntimeError(f"incorrect KV reload block count for {row['request_id']}")
        row["reloaded_blocks"] = reloaded
        amount = reloaded * page_bytes
    transferred = event["bytes"]
    if "hbm_prefix_bytes" in row or "hbm_prefix_bytes" in event:
        row.update(hbm_prefix_bytes=event.get("hbm_prefix_bytes", 0),
                   shared_prefix_bytes=event.get("shared_prefix_bytes", 0),
                   host_suffix_bytes=event.get("host_suffix_bytes", 0),
                   hbm_prefix_copy_ns=event.get("hbm_prefix_copy_ns", 0),
                   transferred_bytes=transferred)
    if transferred + row.get("hbm_prefix_bytes", 0) != amount:
        raise RuntimeError(f"incorrect KV reload for {row['request_id']}")
    if verify and event.get("verified_device_bytes") != amount:
        raise RuntimeError(f"incorrect HBM warmup readback for {row['request_id']}")
    row.update(kv_ready_ms=event["ready_ms"], **{name: event[name] for name in
                ("storage_bytes", "cached_pages", "recovered_pages", "host_cache_ns",
                 "read_calls", "disk_ns", "upload_ns")})
    if "first_token_ns" in row and "hbm_ready_ns" in event:
        reported = min(event["worker_report_ns"], event.get("early_report_ns", event["worker_report_ns"]))
        marks = (row["client_submitted_ns"], event["reload_submitted_ns"], event["hbm_ready_ns"], reported)
        if marks != tuple(sorted(marks)):
            raise ValueError(f"invalid reload timeline for {row['request_id']}")
        # A request that initially used the device cache can load from storage after preemption.
        if marks[1] <= row["first_token_ns"]:
            if reported > row["first_token_ns"]:
                raise ValueError(f"invalid first-token timeline for {row['request_id']}")
            row["early_reload_completion"] = reported < event["worker_report_ns"]
            row["reload_timeline_ms"] = {
                stage: (finish - start) / 1e6
                for stage, start, finish in zip(("admission_and_dispatch", "reload", "worker_wait",
                                                 "forward_and_delivery"), marks, (*marks[1:], row["first_token_ns"]))
            }
    if "host_ready_ms" in event:
        row["host_ready_ms"] = event["host_ready_ms"]
    if "host_pool_read_bytes" in event:
        used, peak = event["host_pool_read_bytes"], event["host_pool_peak_bytes"]
        capacity = event["host_pool_pages"] * page_bytes
        if used != event["storage_bytes"] or not 0 <= peak <= capacity:
            raise RuntimeError(f"incorrect host pool accounting for {row['request_id']}")
        row.update(host_pool_read_bytes=used, host_pool_peak_bytes=peak)
    if "staging_payload_bytes" in event:
        reused_pages = event.get("shared_read_pages", 0)
        if event["staging_payload_bytes"] != transferred - reused_pages * page_bytes:
            raise RuntimeError(f"incorrect staging charge for {row['request_id']}")
        row.update(staging_payload_bytes=event["staging_payload_bytes"],
                   staging_peak_bytes=event["staging_peak_bytes"])
    if (row["storage_bytes"] + row.get("shared_prefix_bytes", 0) + row.get("host_suffix_bytes", 0)
            + (row["cached_pages"] + row["recovered_pages"]) * page_bytes != transferred):
        raise RuntimeError(f"incorrect cache accounting for {row['request_id']}")

def summarize(trials, limit):
    def percentile(values, fraction=.95):
        ordered = sorted(values)
        return ordered[ceil(len(ordered) * fraction) - 1] if ordered else None

    def describe(group):
        return {"requests": len(group), "ttft_p95_ms": percentile([r["ttft_ms"] for r in group])}

    rows = [row for trial in trials for row in trial]
    seconds = sum(max(row["finished_ms"] for row in trial) - min(row["arrival_ms"] for row in trial)
                  for trial in trials) / 1000
    output = [r["output_tokens"] for r in rows]
    return {
        **describe(rows), "no_reload": describe([r for r in rows if r["blocks"] == 0]),
        "short": describe([r for r in rows if 1 <= r["blocks"] <= 6]),
        "larger": describe([r for r in rows if r["blocks"] >= 7]),
        "medium": describe([r for r in rows if 7 <= r["blocks"] and r["kv_bytes"] < (128 << 20)]),
        "long": describe([r for r in rows if r["kv_bytes"] >= (128 << 20)]),
        "tpot_p95_ms": percentile([(r["token_ms"][-1] - r["token_ms"][0]) / (r["output_tokens"] - 1)
                                   for r in rows if r["output_tokens"] > 1]),
        "response_p95_ms": percentile([r["finished_ms"] - r["arrival_ms"] for r in rows]),
        "requests_per_s": len(rows) / seconds, "tokens_per_s": sum(output) / seconds,
        "output": {"min": min(output), "p50": percentile(output, .5), "p95": percentile(output),
                   "max": max(output), "mean": sum(output) / len(output),
                   "below_32": sum(n < 32 for n in output), "at_limit": sum(n == limit for n in output)},
        "storage_bytes": sum(r["storage_bytes"] for r in rows),
        "cached_pages": sum(r["cached_pages"] for r in rows),
        "recovered_pages": sum(r["recovered_pages"] for r in rows),
    }


def _matches_trace_request(row, request):
    return (row["prompt_tokens"] == request["prompt_tokens"]
            and row["output_tokens"] == request["output_tokens"]
            and row["planned_arrival_ms"] == request["arrival_ms"])


def audit(work, *, superload_label="superload"):
    if not superload_label or Path(superload_label).name != superload_label:
        raise ValueError("expected a SuperLoad result label")
    plan = json.loads((work / "public-serving-plan.json").read_bytes())
    by_timestamp = plan.get("arrival_mode") == "trace"
    manifest_path = work / "manifest.json"
    if not manifest_path.is_file():
        manifest_path = work / "prefix-store" / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    expected = {job["id"]: job for session in plan["sessions"] for job in session["requests"]}
    if not expected:
        raise ValueError("the workload has no user requests")
    metrics = {}
    reference = {}
    cache_page_counts = set()
    uncoded_cache_pages = set()
    repeats = None
    warmup_requests = None
    engine_config = None
    for method in SERVING_METHODS:
        label = superload_label if method == "superload" else method
        data = json.loads((work / f"{label}.json").read_bytes())
        if by_timestamp:
            shared_config = {key: value for key, value in data["engine_config"].items()
                             if key != "async_scheduling"}
            if engine_config is None:
                engine_config = shared_config
            elif shared_config != engine_config:
                raise ValueError(f"{method}: different engine configuration")
        count = data.get("warmup_requests", 0)
        if warmup_requests is None:
            warmup_requests = count
            if count:
                warm, measured = split_warmup(plan, count)
                warm_expected = {job["id"]: job for session in warm for job in session["requests"]}
                expected = {job["id"]: job for session in measured for job in session["requests"]}
        if count != warmup_requests:
            raise ValueError(f"{method}: different warm-up length")
        if count:
            warmup_trials = data["warmup_trials"]
            if (len(warmup_trials) != len(data["trials"])
                    or any(len(trial) != count or {row["case_id"] for row in trial} != warm_expected.keys()
                           for trial in warmup_trials)):
                raise ValueError(f"{method}: incomplete warm-up request coverage")
            if by_timestamp and any(not _matches_trace_request(row, warm_expected[row["case_id"]])
                                    for trial in warmup_trials for row in trial):
                raise ValueError(f"{method}: warm-up request differs from the trace")
        config = data["reload_config"]
        dynamic_bidaw = method == "bidaw" and "bidaw_cache_pages" in config
        dynamic_strata = method == "strata-io" and "strata_cache_pages" in config
        if dynamic_strata:
            budget = config["strata_cache_pages"]
        elif dynamic_bidaw:
            budget = config["bidaw_cache_pages"]
        else:
            budget = len(config.get("parity_pairs", config.get("cached_pages", ())))
        cache_page_counts.add(budget)
        if method == "superload" and "parity_pairs" in config:
            if not (config.get("parity_reuse_staging") and config.get("parity_keep_for_pending")):
                raise ValueError("the SuperLoad run did not enable both parity retention options")
            uncoded_cache_pages.add(tuple(peer for _, peer in config["parity_pairs"]))
        elif not (dynamic_bidaw or dynamic_strata):
            uncoded_cache_pages.add(tuple(config["cached_pages"]))
        slots = config["buffer_count"]
        staging_pages = slots * config["buffer_pages"]
        matched_budget = staging_pages == 84
        if config.get("device_scatter_async") and not config.get("register_staging"):
            staging_pages += config["device_scatter_pages"]
            matched_budget = 0 <= 84 - staging_pages < slots
        if not matched_budget or data["phase"] != method:
            raise ValueError(f"{method}: incorrect method or staging budget")
        if data["verified_warmup_hbm_bytes"] <= 0:
            raise ValueError(f"{method}: missing HBM readback")
        if repeats is None:
            repeats = len(data["trials"])
        if not repeats or len(data["trials"]) != repeats:
            raise ValueError(f"{method}: incorrect replay count")
        totals = {"first_token_matches_fifo": 0, "complete_outputs_match_fifo": 0}
        for trial_index, trial in enumerate(data["trials"]):
            if len(trial) != len(expected) or {row["case_id"] for row in trial} != expected.keys():
                raise ValueError(f"{method}: incomplete request coverage")
            for row in trial:
                case = row["case_id"]
                if row["prompt_tokens"] != expected[case]["prompt_tokens"]:
                    raise ValueError(f"{method}: incorrect prompt length")
                if not 1 <= row["output_tokens"] <= plan["max_output"]:
                    raise ValueError(f"{method}: output token cap exceeded")
                if by_timestamp and not _matches_trace_request(row, expected[case]):
                    raise ValueError(f"{method}: request differs from the trace")
                if row["kv_bytes"] != row["blocks"] * manifest["page_bytes"]:
                    raise ValueError(f"{method}: incorrect logical reload size")
                generated = (row["first_token_id"], row["output_sha256"], row["blocks"])
                if method == "fifo":
                    reference[trial_index, case] = generated
                first, full, blocks = reference[trial_index, case]
                if row["blocks"] != blocks:
                    raise ValueError(f"{method}: different matched prefix")
                totals["first_token_matches_fifo"] += generated[0] == first
                totals["complete_outputs_match_fifo"] += generated[1] == full
        measured = summarize(data["trials"], plan["max_output"])
        if any(measured[name] != value for name, value in data["metrics"].items()):
            raise ValueError(f"{method}: report does not match per-request data")
        metrics[method] = {**measured, **totals,
                           "verified_warmup_hbm_bytes": data["verified_warmup_hbm_bytes"]}
    if len(cache_page_counts) != 1 or len(uncoded_cache_pages) > 1:
        raise ValueError("serving methods did not have matched page caches")
    summary = {"model": Path(plan["model"]).name, "sessions": len(plan["sessions"]),
               "dataset": plan["dataset"], "requests_per_replay": len(expected), "context": plan["max_context"],
               "output_limit": plan["max_output"], "session_rate": plan["session_rate"], "think_ms": plan["think_ms"],
               "trimmed_requests": sum(job["trimmed_tokens"] > 0 for job in expected.values()),
               "cache_pages": cache_page_counts.pop(), "page_bytes": manifest["page_bytes"], "repeats": repeats,
               "metrics": metrics, **({"warmup_requests": warmup_requests} if warmup_requests else {})}
    if by_timestamp:
        baselines = [method for method in SERVING_METHODS if method != "superload"]
        comparisons = {}
        for name in ("ttft_p95_ms", "tokens_per_s", "response_p95_ms"):
            higher_is_better = name == "tokens_per_s"
            choose = max if higher_is_better else min
            method = choose(baselines, key=lambda method: metrics[method][name])
            baseline = metrics[method][name]
            candidate = metrics["superload"][name]
            improvement = (candidate - baseline) if higher_is_better else (baseline - candidate)
            comparisons[name] = {"baseline": method, "baseline_value": baseline, "superload_value": candidate,
                                 "improvement_pct": 100 * improvement / baseline}
        summary.update(superload_label=superload_label, engine_config=engine_config,
                       superload_vs_best_baseline=comparisons,
                       meets_superload_targets=(comparisons["ttft_p95_ms"]["improvement_pct"] >= 30
                                                and comparisons["tokens_per_s"]["improvement_pct"] >= 30
                                                and comparisons["response_p95_ms"]["improvement_pct"] >= 0))
    return summary


def audit_archive(path):
    with TemporaryDirectory(prefix="superload-serving-") as directory, ZipFile(path) as archive:
        if "batch-01/public-serving-plan.json" in archive.namelist():
            from macro.resume_results import audit_resume

            return audit_resume(archive, Path(directory))
        work = Path(directory)
        if "bailian-comparisons.json" in archive.namelist():
            from macro.bailian_results import audit_bailian_archive

            summary = audit_bailian_archive(archive, work)
            for backend in ('mooncake', 'lmcache'):
                connector_path = Path(path).with_name(backend + '.zip')
                if connector_path.exists():
                    from macro.connector_results import audit_connector_archive
                    with ZipFile(connector_path) as connector_archive:
                        result = audit_connector_archive(connector_archive, archive, backend)
                        summary.setdefault('stock_connector_baselines', {})[result['baseline']] = result
            return summary
        for name in ("public-serving-plan.json", "manifest.json", *(f"{method}.json" for method in SERVING_METHODS)):
            (work / name).write_bytes(archive.read(name))
        return audit(work)


async def run(args, plan):
    import vllm
    from vllm.config import KVTransferConfig
    from vllm.config.compilation import CompilationMode
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM

    phase = args.phase
    shared = getattr(args, "kv_connector_extra_config", None) or {}
    seed = phase == "seed"
    gqa_nz = args.qwen3_gqa_nz
    async_gqa_nz = gqa_nz and not args.sync_scheduling
    async_nz = args.async_mla_nz or async_gqa_nz
    native_seed = (seed and args.mla_nz and args.nz_prefix_reuse in ("native", "full")
                   and args.native_nz_seed is not False)
    warmup_split = split_warmup(plan, args.warmup_requests) if args.warmup_requests else None
    work = args.work.resolve()
    label = args.label or phase
    telemetry = Path(shared.get("stats_path") or work / f"{label}-loads.jsonl")
    result_path = work / f"{label}.json"
    if telemetry.exists() or result_path.exists():
        raise FileExistsError(label)
    model = plan["model"]
    by_timestamp = plan.get("arrival_mode") == "trace"
    store_path = Path(shared.get("path") or work / (
        "prefix-store-nd" if seed and args.mla_nz and not native_seed else "prefix-store"))
    indexed_prefixes = shared.get("indexed_prefixes", by_timestamp)
    nz_prefix_reload = args.mla_nz and phase == "superload"
    native_stripes = nz_prefix_reload and args.nz_prefix_reuse == "native"
    native_async = native_stripes and args.async_mla_nz
    early_mla_completion = (bool(shared["early_completion"]) if "early_completion" in shared
                            else native_async or args.early_mla_completion)
    canonical_pages = shared.get("nz_canonical_pages", args.nz_canonical_pages or (
        native_stripes and (store_path / "native-page-aliases.json").is_file()
    ))
    store = None
    reload_config = {}
    policy = "superload"
    if not seed:
        metadata = json.loads((store_path / "manifest.json").read_bytes())
        store = PrefixStore(store_path, model=metadata["model"], block_size=BLOCK_SIZE, indexed=indexed_prefixes)
        policy, chunk, capacity, slots = CONNECTOR_COMPARISON[phase]
        cache = {} if {"cached_pages", "parity_pairs"} & shared.keys() else cache_settings(
            phase, store, args.cache_pages, disk_hrrn_only=args.bidaw_disk_hrrn_only,
            superload_cache=args.superload_cache,
            warmup_sessions=warmup_split[0] if args.warmup_hot_host_cache else (),
            native_aliases=store.read_native_aliases() if canonical_pages else None,
        )
        if "bidaw_cache_pages" in cache:
            policy = "bidaw"
        reload_config = {"chunk_pages": chunk, "buffer_pages": capacity, "buffer_count": slots, **cache}
        if args.read_workers is not None:
            reload_config["read_workers"] = args.read_workers
        if args.trace_reload:
            reload_config["trace_reload"] = True
        if phase == "superload":
            chunk_rules = {"read_chunk_policy", "contended_chunk_pages", "min_chunk_pages",
                           "first_chunk_pages", "tail_chunk_pages"}
            if args.first_chunk_pages is None and args.tail_chunk_pages is None:
                largest = shared.get("chunk_pages", args.chunk_pages or SUPERLOAD_CHUNK_PAGES)
                reload_config.update(
                    chunk_pages=largest,
                    short_chunk_pages=args.short_chunk_pages or SUPERLOAD_SHORT_CHUNK_PAGES,
                )
                if args.min_chunk_pages is not None or not chunk_rules & shared.keys():
                    reload_config["min_chunk_pages"] = args.min_chunk_pages or min(SUPERLOAD_MIN_CHUNK_PAGES, largest)
            else:
                reload_config.update({name: value for name, value in (
                    ("chunk_pages", args.chunk_pages), ("short_chunk_pages", args.short_chunk_pages),
                    ("first_chunk_pages", args.first_chunk_pages), ("tail_chunk_pages", args.tail_chunk_pages),
                ) if value is not None})
            if args.superload_scatter_library:
                scatter_options = reload_config | shared
                reload_config.update(
                    device_scatter_library=str(args.superload_scatter_library.resolve()),
                    device_scatter_pages=max(scatter_options.get(option) or 0 for option in (
                        "chunk_pages", "short_chunk_pages", "first_chunk_pages", "tail_chunk_pages",
                        "contended_chunk_pages")),
                )
                if args.superload_async_scatter:
                    reload_config["device_scatter_async"] = True
                    if args.superload_direct_pinned:
                        reload_config["register_staging"] = True
            reload_config.update({key: shared[key] for key in RELOAD_OPTION_NAMES & shared.keys()})
            if reload_config.get("device_scatter_async") and "buffer_pages" not in shared:
                pages = reload_config.get("device_scatter_pages", 4)
                capacity = (84 if reload_config.get("register_staging") else 84 - pages) // reload_config["buffer_count"]
                if capacity < pages:
                    raise ValueError("asynchronous scatter and all staging slots must fit in 84 pages")
                reload_config["buffer_pages"] = capacity

    strata = policy == "strata"
    legacy_suffixes = args.nz_prefix_reuse in HALF_PAGE_REUSE_MODES
    device_prefix_cache = shared.get("device_prefix_cache", args.device_prefix_cache or native_stripes) and not seed
    if device_prefix_cache:
        reload_config["device_prefix_cache"] = True
    scheduler = {"async_scheduling": async_gqa_nz} if args.sync_scheduling or async_gqa_nz else {}
    if native_seed:
        scheduler["additional_config"] = {"enable_kv_nz": True}
    if strata:
        options, scheduler = strata_benchmark.configuration(args, asynchronous=async_nz)
        reload_config.update(options, implementation="strata")
    elif args.bidaw_arrival_prefetch:
        name = "AsyncBidawScheduler" if async_nz else "BidawScheduler"
        scheduler["scheduler_cls"] = f"superload.integrations.bidaw_vllm.{name}"
        scheduler["async_scheduling"] = async_nz
        reload_config["bidaw_arrival_prefetch"] = True
    elif phase == "libra":
        batch_stats = work / f"{label}-batches.jsonl" if args.libra_batch_stats else None
        scheduler = libra_benchmark.scheduler_args(args.libra_tbt_ms, batch_stats)
        reload_config.update(implementation=LIBRA_IMPLEMENTATION, libra_tbt_ms=args.libra_tbt_ms)
    connector, module = "SuperLoadConnector", "superload.integrations.vllm_ascend"
    if strata:
        connector, module = "StrataConnector", strata_benchmark.CONNECTOR_MODULE
        if args.mla_nz:
            scheduler["worker_cls"] = "macro.nz_strata_worker.StrataNZWorker"
    if args.mla_nz and not seed:
        scheduler.setdefault("additional_config", {})["enable_kv_nz"] = True
        if args.async_mla_nz:
            scheduler["async_scheduling"] = True
            if phase == "superload":
                reload_config["allow_async_mla_nz"] = True
        if early_mla_completion:
            scheduler["scheduler_cls"] = "superload.integrations.early_vllm.EarlyCompletionScheduler"
            reload_config["early_completion"] = shared.get("early_completion") or f"superload-kv-{uuid4().hex}"
        if args.prefill_coalesce_ms:
            coalescing_class = "PrefillCoalescingScheduler"
            if args.early_mla_completion:
                coalescing_class = "EarlyPrefillCoalescingScheduler"
            elif args.async_mla_nz:
                coalescing_class = "AsyncPrefillCoalescingScheduler"
            scheduler["scheduler_cls"] = f"superload.integrations.prefill_vllm.{coalescing_class}"
            reload_config.update(prefill_coalesce_ms=args.prefill_coalesce_ms,
                                 prefill_coalesce_seqs=args.prefill_coalesce_seqs)
        if phase == "superload":
            if args.share_kv_reads:
                reload_config.setdefault("share_reads", True)
                reload_config.setdefault("share_h2d", args.share_kv_h2d)
            from macro.nz_snapshot import LEGACY_PREFIX_TOKENS
            connector, module = "NZSuperLoadConnector", "superload.integrations.vllm_nz"
            scatter_pages = (reload_config.get("device_scatter_pages", 4)
                             if reload_config.get("device_scatter_async") and not reload_config.get("register_staging")
                             else 0)
            reload_config.update(nz_prefix_reuse=args.nz_prefix_reuse, byte_staging=True,
                                 buffer_count=1, buffer_pages=84 - scatter_pages)
            if native_stripes:
                reload_config["nz_prefix_wait_ms"] = (DEFAULT_NATIVE_PREFIX_WAIT_MS if args.nz_prefix_wait_ms is None
                                                      else args.nz_prefix_wait_ms)
            if args.nz_read_through:
                reload_config["host_cache_pages"] = len(reload_config.get("cached_pages", ()))
            if canonical_pages:
                reload_config["nz_canonical_pages"] = True
            if legacy_suffixes:
                reload_config["nz_prefix_tokens"] = LEGACY_PREFIX_TOKENS
    if gqa_nz:
        scheduler["worker_cls"] = QWEN3_NZ_WORKER
        reload_config["qwen3_gqa_nz"] = True
        if phase == "superload":
            scatter_pages = (reload_config.get("device_scatter_pages", 4)
                             if reload_config.get("device_scatter_async") and not reload_config.get("register_staging")
                             else 0)
            reload_config.update(byte_staging=True, buffer_count=1, buffer_pages=84 - scatter_pages)
    reload_config.update({key: shared[key] for key in ("byte_staging", "buffer_count", "buffer_pages",
                                                        "host_cache_pages", "nz_prefix_tokens") if key in shared})
    pooled_superload = (phase == "superload" and args.superload_cache == "raw" and not legacy_suffixes
                        and ("host_cache_pages" not in shared or "host_pool_pages" in shared))
    if strata or policy == "bidaw" or pooled_superload:
        reload_config["host_pool_pages"] = shared.get("host_pool_pages", 84 + args.cache_pages)
        if pooled_superload:
            reload_config["byte_staging"] = True
            reload_config.pop("host_cache_pages", None)
    failure_policy = {"kv_load_failure_policy": "fail"} if async_gqa_nz else {}
    transfer = KVTransferConfig(
        kv_connector=connector, kv_role="kv_consumer" if args.mla_nz and not seed else "kv_both",
        kv_connector_module_path=module,
        **failure_policy,
        kv_connector_extra_config={"path": str(store_path), "mode": "seed" if seed else "load",
                                   "policy": policy, "io": "direct", "short_pages": SHORT_RELOAD_PAGES,
                                   "stats_path": str(telemetry), "max_requests": 256,
                                   "verify_id_prefix": f"{label}-warm-", "indexed_prefixes": indexed_prefixes,
                                   "seed_reference_id_prefix": "native-reference-" if args.native_nz_seed else None,
                                   **reload_config},
    )
    compilation = {"cudagraph_mode": "FULL_DECODE_ONLY"} if args.decode_graph else {}
    if args.piecewise_prefill_graph:
        graph_mode = "PIECEWISE" if async_gqa_nz else "FULL_AND_PIECEWISE"
        compilation.update(cudagraph_mode=graph_mode, mode=CompilationMode.VLLM_COMPILE)
    token_budget = args.prefill_batch_tokens or plan["max_context"]
    graph_sizes = args.decode_graph_sizes
    if async_gqa_nz and graph_sizes is None:
        graph_sizes = list(QWEN3_NZ_GRAPH_SIZES)
    if graph_sizes:
        if graph_sizes[-1] > token_budget:
            raise ValueError("graph capture sizes exceed the serving engine's token budget")
        compilation["cudagraph_capture_sizes"] = graph_sizes
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=model, tensor_parallel_size=1, dtype="bfloat16", enforce_eager=not args.decode_graph,
        block_size=BLOCK_SIZE, enable_prefix_caching=strata or device_prefix_cache, max_model_len=plan["max_context"],
        max_num_batched_tokens=token_budget, max_num_seqs=args.max_num_seqs,
        kv_cache_memory_bytes=args.kv_cache_memory_mib << 20, kv_transfer_config=transfer,
        compilation_config=compilation, **scheduler,
    ))
    result = {"phase": phase, "label": label, "vllm_version": vllm.__version__, "reload_config": reload_config,
              "engine_config": {"max_num_seqs": args.max_num_seqs, "decode_graph": args.decode_graph}}
    if gqa_nz:
        result["engine_config"].update(kv_layout=GQA_NZ_LAYOUT, max_num_batched_tokens=token_budget,
                                       kv_cache_memory_mib=args.kv_cache_memory_mib)
    if args.reset_hbm_prefix_before_measurement:
        result["reset_hbm_prefix_before_measurement"] = True
    if args.prefill_batch_tokens:
        result["engine_config"]["max_num_batched_tokens"] = token_budget
    if args.kv_cache_memory_mib != 6144:
        result["engine_config"]["kv_cache_memory_mib"] = args.kv_cache_memory_mib
    if args.mla_nz:
        result["engine_config"]["kv_layout"] = "mla-bf16-nz16"
    if args.sync_scheduling:
        result["engine_config"]["async_scheduling"] = False
    if async_nz:
        result["engine_config"]["async_scheduling"] = True
    if graph_sizes:
        result["engine_config"]["decode_graph_sizes"] = graph_sizes
    if args.piecewise_prefill_graph:
        result["engine_config"]["requested_cudagraph_mode"] = compilation["cudagraph_mode"]
    try:
        if async_gqa_nz:
            result["resolved_engine_config"] = resolved_engine_config(engine.vllm_config)
            result["vllm_ascend_version"] = version("vllm-ascend")
        if seed:
            # Only materialize already-observed history. This phase contributes no serving samples.
            params = SamplingParams(max_tokens=1, temperature=0, output_kind=RequestOutputKind.DELTA)
            for i, job in enumerate(plan["seed_prompts"]):
                await generate(engine, params, job, f"seed-{i}", time.perf_counter_ns(), 0)
            result["seeded_prefixes"] = len(plan["seed_prompts"])
            if args.native_nz_seed and by_timestamp:
                warm, _ = split_warmup(plan, plan["trace_warmup_requests"])
                references = []
                for session in warm:
                    for job in session["requests"]:
                        row = await generate(engine, params, job, f"native-reference-{job['id']}",
                                             time.perf_counter_ns(), 0)
                        references.append({"case_id": job["id"], "first_token_id": row["first_token_id"]})
                result["native_recompute_first_tokens"] = references
        else:
            params = SamplingParams(max_tokens=plan["max_output"], temperature=0, ignore_eos=False,
                                    output_kind=RequestOutputKind.DELTA)
            check_sessions = warmup_split[0] if warmup_split else plan["sessions"]
            warm = next((s for s in check_sessions if any(j["blocks"] for j in s["requests"])), None)
            if warm is None:
                warm = next(s for s in plan["sessions"] if any(j["blocks"] for j in s["requests"]))
            if strata or warmup_split:
                job = next(job for job in warm["requests"] if job["blocks"])
                verify_params = SamplingParams(max_tokens=1, temperature=0, output_kind=RequestOutputKind.DELTA)
                row = await generate(engine, verify_params if by_timestamp else params, job,
                                     f"{label}-warm-{job['id']}", time.perf_counter_ns(), 0)
                warm_rows = [{**row, "case_id": job["id"]}]
            else:
                warm_rows = await replay(engine, params, {**plan, "think_ms": 0}, [{**warm, "arrival_ms": 0}],
                                         f"{label}-warm", bidaw=policy == "bidaw")
            trials = []
            warmup_trials = []
            for n in range(args.repeat):
                run_label = f"{label}-run-{n}"
                sessions = plan["sessions"]
                start = None
                if warmup_split:
                    warm_sessions, measured_sessions = warmup_split
                    warm_start = time.perf_counter_ns()
                    warmed = await replay(engine, params, plan, warm_sessions, run_label,
                                          bidaw=policy == "bidaw", start=warm_start)
                    warmup_trials.append(warmed)
                    if args.reset_hbm_prefix_before_measurement:
                        await reset_hbm_prefix_cache(engine)
                    start = time.perf_counter_ns()
                    elapsed_ms = (start - warm_start) / 1e6
                    finished = {row["session"]: row["finished_ms"] for row in warmed}
                    sessions = measured_sessions
                    if not by_timestamp:
                        sessions = [
                            {**s, "arrival_ms": max(s["arrival_ms"],
                                                    finished[s["record"]] + plan["think_ms"] - elapsed_ms)}
                            if s["record"] in finished else s
                            for s in measured_sessions
                        ]
                trials.append(await replay(engine, params, plan, sessions, run_label,
                                           bidaw=policy == "bidaw", start=start, trace=args.trace_reload))
                print(f"{label} replay {n + 1}/{args.repeat} finished", flush=True)
    finally:
        engine.shutdown()
    if seed and args.mla_nz:
        from macro.nz_snapshot import build_nz_snapshot, finalize_native_snapshot, index_native_aliases
        if native_seed:
            finalize_native_snapshot(store_path)
            result["native_nz_seed"] = True
        else:
            build_nz_snapshot(work, nd_name=store_path.name, nz_name="prefix-store", in_place=by_timestamp,
                              legacy_suffixes=legacy_suffixes)
        if args.nz_canonical_pages or (native_seed and by_timestamp and args.nz_prefix_reuse == "native"):
            result["native_page_aliases"] = len(index_native_aliases(work / "prefix-store", plan["seed_prompts"]))
        if not by_timestamp and not native_seed:
            (store_path / "kv.bin").unlink()
    elif not seed:
        track_retries = (gqa_nz or nz_prefix_reload) and not legacy_suffixes
        events = read_events(telemetry, track_retries=track_retries)
        if early_mla_completion and args.trace_reload:
            early_events = read_events(Path(f"{telemetry}.early-loads.jsonl"), track_retries=track_retries)
            for request_id, event in early_events.items():
                initial = events[request_id]
                attempts = [initial, *initial.get("retries", ())]
                for report in (event, *event.get("retries", ())):
                    timestamp = report["early_report_ns"]
                    ready = [attempt for attempt in attempts if attempt["hbm_ready_ns"] <= timestamp]
                    if not ready or "early_report_ns" in ready[-1]:
                        raise ValueError(f"unmatched early reload notification for {request_id}")
                    ready[-1]["early_report_ns"] = timestamp
        if nz_prefix_reload:
            result["nz_prefix_reuse"] = args.nz_prefix_reuse
        attach_loads(warm_rows, events, plan["sessions"], store, verify=True, strata=strata,
                     device_prefix_cache=device_prefix_cache, nz_prefix_reload=nz_prefix_reload)
        if warmup_split:
            for rows in warmup_trials:
                attach_loads(rows, events, plan["sessions"], store, strata=strata,
                             device_prefix_cache=device_prefix_cache, nz_prefix_reload=nz_prefix_reload)
            result.update(warmup_requests=args.warmup_requests, warmup_trials=warmup_trials)
        for rows in trials:
            attach_loads(rows, events, plan["sessions"], store, strata=strata,
                         device_prefix_cache=device_prefix_cache, nz_prefix_reload=nz_prefix_reload)
        verified = sum(event.get("verified_device_bytes", 0) for event in events.values())
        if verified <= 0:
            raise RuntimeError("warmup did not check any HBM data")
        result.update(trials=trials, verified_warmup_hbm_bytes=verified,
                      metrics=summarize(trials, plan["max_output"]))
    write_json(result, result_path)
    print(json.dumps(result.get("metrics", result)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "seed", "audit", *CONNECTOR_COMPARISON))
    parser.add_argument("--work", type=Path)
    parser.add_argument("--archive", type=Path, help="recompute a published measurement archive")
    parser.add_argument("--model", default="/models/Qwen2.5-3B-Instruct")
    parser.add_argument("--dataset", type=Path,
                        default=Path("/models/datasets/ShareGPT/ShareGPT_V3_unfiltered_cleaned_split.json"))
    parser.add_argument("--sessions", type=positive, default=64)
    parser.add_argument("--session-rate", type=float, default=1.5)
    parser.add_argument("--think-ms", type=positive, default=1000)
    parser.add_argument("--max-context", type=positive, default=8192)
    parser.add_argument("--max-output", type=positive, default=256)
    parser.add_argument("--random-seed", type=int, default=20261206)
    parser.add_argument("--cache-pages", type=positive, default=32)
    parser.add_argument("--superload-cache", choices=("parity", "raw"), default="raw",
                        help="store XOR pairs or the same second endpoints as original pages")
    parser.add_argument("--device-prefix-cache", action="store_true",
                        help="enable the vLLM device prefix cache in the replay")
    parser.add_argument("--superload-scatter-library", type=Path,
                        help="use contiguous H2D followed by Ascend AIV scatter for SuperLoad chunks")
    parser.add_argument("--superload-async-scatter", action="store_true",
                        help="queue the scatter uploads and kernel on one Ascend stream")
    parser.add_argument("--superload-direct-pinned", action="store_true",
                        help="read directly into the pinned host staging arena used by asynchronous H2D")
    parser.add_argument("--trace-reload", action="store_true", help="record first-token stages for SuperLoad and FIFO")
    parser.add_argument("--prefill-batch-tokens", type=positive,
                        help="set the serving engine's per-step token budget, including decode tokens")
    parser.add_argument("--prefill-coalesce-ms", type=positive,
                        help="maximum wait to collect vacancies for a shared prefill step")
    parser.add_argument("--prefill-coalesce-seqs", type=positive, default=2,
                        help="number of vacancies to collect when enough requests are waiting")
    parser.add_argument("--bidaw-arrival-prefetch", action="store_true",
                        help="start Bidaw SSD preparation at request arrival even with device prefix caching")
    parser.add_argument("--bidaw-disk-hrrn-only", action="store_true",
                        help="replay the historical Bidaw sorting-only configuration")
    parser.add_argument("--read-workers", type=positive,
                        help="maximum SSD reader threads for native NZ SuperLoad, Bidaw or Strata I/O")
    parser.add_argument("--share-kv-reads", action="store_true",
                        help="coalesce concurrent reads of the same immutable KV page")
    parser.add_argument("--share-kv-h2d", action="store_true",
                        help="copy a ready shared page to two HBM destinations in one scatter")
    parser.add_argument("--max-num-seqs", type=positive, default=32)
    parser.add_argument("--kv-cache-memory-mib", type=positive, default=6144)
    parser.add_argument("--decode-graph", action="store_true")
    parser.add_argument("--piecewise-prefill-graph", action="store_true",
                        help="also capture piecewise graphs for mixed prefill batches")
    parser.add_argument("--decode-graph-sizes", type=positive, nargs="+",
                        help="capture these batch token sizes instead of the engine defaults")
    parser.add_argument("--sync-scheduling", action="store_true",
                        help="use vLLM synchronous batch scheduling")
    parser.add_argument("--mla-nz", action="store_true", help="use the native BF16 MLA NZ cache for serving")
    parser.add_argument("--native-nz-seed", action=argparse.BooleanOptionalAction,
                        help="record reference first tokens with native seeding, or request historical ND conversion")
    parser.add_argument("--nz-prefix-reuse", choices=NZ_REUSE_MODES, default="native",
                        help="share native 128-token stripes, use the full-stripe control, or reproduce half-page modes")
    parser.add_argument("--nz-prefix-wait-ms", type=int,
                        help="bound waiting for an in-flight native prefix (0 disables waiting)")
    parser.add_argument("--nz-read-through", action="store_true",
                        help="use the same native NZ host cache pages for read-through LRU")
    parser.add_argument("--nz-canonical-pages", action="store_true",
                        help="index byte-identical native NZ stripes at seed or reuse their file locations in replay")
    parser.add_argument("--async-mla-nz", action="store_true",
                        help="experimentally use asynchronous scheduling with native MLA NZ")
    parser.add_argument("--early-mla-completion", action="store_true",
                        help="report completed copies directly to the asynchronous scheduler")
    parser.add_argument("--chunk-pages", type=positive, help="maximum SuperLoad chunk size in pages")
    parser.add_argument("--kv-connector-extra-config", type=Path,
                        help="SuperLoad load settings shared with the vLLM connector (JSON file)")
    parser.add_argument("--read-chunk-policy", type=Path,
                        help="read-chunk risk budget JSON or a replay summary with frozen_config")
    parser.add_argument("--min-chunk-pages", type=positive, help="minimum progressive chunk size in pages")
    parser.add_argument("--short-chunk-pages", type=positive)
    parser.add_argument("--first-chunk-pages", type=positive, help="first chunk size for legacy replays")
    parser.add_argument("--tail-chunk-pages", type=positive, help="tail chunk size for legacy replays")
    parser.add_argument("--repeat", type=positive, default=1)
    parser.add_argument("--warmup-requests", type=positive,
                        help="replay this many earlier turns before counting requests and latency")
    parser.add_argument("--reset-hbm-prefix-before-measurement", action="store_true",
                        help="clear vLLM HBM prefix entries after warmup and preserve connector caches")
    parser.add_argument("--warmup-hot-host-cache", action="store_true",
                        help="select immutable host-cache pages by prefix accesses in the warmup window")
    parser.add_argument("--label")
    strata_benchmark.add_arguments(parser)
    libra_benchmark.add_arguments(parser)
    parser.add_argument("--qwen3-gqa-nz", action="store_true",
                        help="use the opt-in BF16 Qwen3 NZ worker")
    args = parser.parse_args()
    if args.kv_connector_extra_config is not None or args.read_chunk_policy is not None:
        if args.phase != "superload":
            parser.error("shared reload configuration requires the superload phase")
        try:
            args.kv_connector_extra_config = replay_connector_config(args)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    else:
        args.kv_connector_extra_config = {}
    if args.qwen3_gqa_nz:
        eager = args.sync_scheduling and not args.decode_graph
        piecewise = not args.sync_scheduling and args.decode_graph and args.piecewise_prefill_graph
        replay_phase = args.phase in ("superload", "bidaw", "strata-io")
        if args.mla_nz or not (
            (eager and (args.phase == "seed" or replay_phase)) or (piecewise and replay_phase)
        ):
            parser.error("--qwen3-gqa-nz requires a synchronous eager seed or an eager or PIECEWISE replay")
    native_async = (args.phase == "superload" and args.mla_nz and args.nz_prefix_reuse == "native"
                    and not args.sync_scheduling)
    if native_async:
        args.async_mla_nz = True
        if args.prefill_coalesce_ms:
            parser.error("--prefill-coalesce-ms is unavailable in asynchronous native NZ SuperLoad")
    if args.native_nz_seed is not None and (
        args.phase != "seed" or not args.mla_nz or args.nz_prefix_reuse not in ("native", "full")
    ):
        parser.error("--native-nz-seed and --no-native-nz-seed require native or full-stripe MLA NZ seed mode")
    if args.nz_prefix_wait_ms is not None and (
        args.nz_prefix_wait_ms < 0 or args.phase != "superload" or not args.mla_nz
        or args.nz_prefix_reuse != "native"
    ):
        parser.error("--nz-prefix-wait-ms requires native NZ SuperLoad and a nonnegative duration")
    if args.nz_read_through and (args.phase != "superload" or not args.mla_nz
                                 or args.nz_prefix_reuse != "native" or args.superload_cache != "raw"):
        parser.error("--nz-read-through requires native NZ SuperLoad and --superload-cache raw")
    if args.nz_canonical_pages and (
        not args.mla_nz or args.nz_prefix_reuse != "native"
        or not (args.phase == "seed" or args.phase == "superload" and args.superload_cache == "raw")
    ):
        parser.error("--nz-canonical-pages requires native NZ seed or SuperLoad replay with --superload-cache raw")
    if args.archive is not None:
        if args.phase != "audit" or args.work is not None or args.label is not None:
            parser.error("--archive requires audit and takes no --work or --label")
        print(json.dumps(audit_archive(args.archive), ensure_ascii=False, indent=2))
        return
    if args.work is None:
        parser.error("--work is required without --archive")
    if args.share_kv_reads and (args.phase != "superload" or not args.mla_nz
                                or args.nz_prefix_reuse in HALF_PAGE_REUSE_MODES):
        parser.error("--share-kv-reads requires whole-page SuperLoad MLA NZ")
    if args.share_kv_h2d and (not args.share_kv_reads or not args.superload_scatter_library):
        parser.error("--share-kv-h2d requires --share-kv-reads and --superload-scatter-library")
    if args.mla_nz and (not (args.sync_scheduling or args.async_mla_nz)
                        or args.phase not in ("seed", *SERVING_METHODS)):
        parser.error("--mla-nz requires an explicit scheduling mode in a seed or serving phase")
    if args.async_mla_nz:
        supported = (args.phase in ("fifo", "superload")
                     or (args.phase == "strata-io" and args.strata_io_only)
                     or (args.phase == "bidaw" and args.bidaw_arrival_prefetch))
        if not args.mla_nz or args.sync_scheduling or not supported:
            parser.error("--async-mla-nz requires native MLA NZ with FIFO, SuperLoad, "
                         "--strata-io-only, or --bidaw-arrival-prefetch")
    if args.early_mla_completion and (not args.async_mla_nz or args.phase != "superload"):
        parser.error("--early-mla-completion requires asynchronous MLA SuperLoad")
    if args.mla_nz and args.phase == "superload" and args.superload_cache != "raw":
        parser.error("MLA NZ prefix reuse requires --superload-cache raw")
    if args.piecewise_prefill_graph and (not args.decode_graph or args.phase not in SERVING_METHODS):
        parser.error("--piecewise-prefill-graph requires a serving replay with --decode-graph")
    if args.decode_graph_sizes:
        sizes = args.decode_graph_sizes
        if not args.decode_graph or sizes != sorted(set(sizes)):
            parser.error("--decode-graph-sizes requires --decode-graph and strictly increasing sizes")
        if not args.piecewise_prefill_graph and sizes[-1] > args.max_num_seqs:
            parser.error("decode-only capture sizes must fit within --max-num-seqs")
    if args.warmup_requests and args.phase not in SERVING_METHODS:
        parser.error("--warmup-requests requires a serving replay")
    if args.reset_hbm_prefix_before_measurement and not args.warmup_requests:
        parser.error("--reset-hbm-prefix-before-measurement requires --warmup-requests")
    if args.warmup_hot_host_cache and (not args.warmup_requests or args.phase not in ("superload", "fifo", "chunk-rr", "libra")
                                       or (args.phase == "superload" and args.superload_cache != "raw")):
        parser.error("--warmup-hot-host-cache requires a warmup and a fixed raw host cache")
    if args.device_prefix_cache and args.phase not in SERVING_METHODS:
        parser.error("--device-prefix-cache requires a serving replay")
    if args.superload_scatter_library and args.phase != "superload":
        parser.error("--superload-scatter-library requires SuperLoad's ordinary chunk selection")
    if args.superload_async_scatter and not args.superload_scatter_library:
        parser.error("--superload-async-scatter requires --superload-scatter-library")
    if args.superload_direct_pinned and not ((args.mla_nz or args.qwen3_gqa_nz) and args.superload_async_scatter):
        parser.error("--superload-direct-pinned requires NZ KV and --superload-async-scatter")
    if args.trace_reload and args.phase not in ("superload", "fifo"):
        parser.error("--trace-reload requires a SuperLoad or FIFO replay")
    if args.prefill_batch_tokens and (args.phase not in ("seed", *SERVING_METHODS)
                                      or args.prefill_batch_tokens < args.max_num_seqs):
        parser.error("--prefill-batch-tokens requires seed or serving and room for every decode sequence")
    if args.prefill_coalesce_ms and (not args.mla_nz or args.phase not in ("superload", "fifo")):
        parser.error("--prefill-coalesce-ms requires MLA NZ serving with SuperLoad or FIFO")
    if args.prefill_coalesce_ms and not 2 <= args.prefill_coalesce_seqs <= args.max_num_seqs:
        parser.error("--prefill-coalesce-seqs must fit within the sequence capacity and be at least two")
    if args.prefill_coalesce_seqs != 2 and not args.prefill_coalesce_ms:
        parser.error("--prefill-coalesce-seqs requires --prefill-coalesce-ms")
    if args.phase != "superload" and args.superload_cache != "parity":
        parser.error("--superload-cache applies to SuperLoad")
    if args.bidaw_arrival_prefetch and (args.phase != "bidaw" or args.bidaw_disk_hrrn_only):
        parser.error("--bidaw-arrival-prefetch requires the Bidaw host cache")
    if args.bidaw_disk_hrrn_only and args.phase != "bidaw":
        parser.error("--bidaw-disk-hrrn-only applies to the Bidaw replay")
    if args.read_workers is not None and not (
        (args.phase == "superload" and (args.mla_nz or args.qwen3_gqa_nz))
        or (args.phase == "bidaw" and not args.bidaw_disk_hrrn_only)
        or args.phase == "strata-io"
    ):
        parser.error("--read-workers requires native NZ SuperLoad, Bidaw with its host cache, or Strata I/O")
    if (args.phase == "superload" and (args.read_workers or 1) > 1
            and args.superload_cache != "raw"):
        parser.error("parallel NZ SuperLoad reads require --superload-cache raw")
    if args.phase != "superload" and any((args.chunk_pages, args.min_chunk_pages, args.short_chunk_pages,
                                          args.first_chunk_pages, args.tail_chunk_pages)):
        parser.error("chunk overrides apply to SuperLoad")
    if args.min_chunk_pages is not None:
        if args.first_chunk_pages is not None or args.tail_chunk_pages is not None:
            parser.error("--min-chunk-pages cannot be combined with legacy first or tail chunk overrides")
        cap = args.kv_connector_extra_config.get("chunk_pages", args.chunk_pages or SUPERLOAD_CHUNK_PAGES)
        if args.min_chunk_pages > cap:
            parser.error("--min-chunk-pages cannot exceed the maximum chunk size")
    args.work.mkdir(parents=True, exist_ok=True)
    path = args.work / "serving-plan.json"
    if args.phase == "plan":
        if (not isfinite(args.session_rate) or args.session_rate <= 0
                or args.max_output + BLOCK_SIZE >= args.max_context):
            parser.error("expected a positive session rate and enough prompt space")
        if path.exists():
            raise FileExistsError(path)
        plan = build_plan(args.dataset, args.model, args.sessions, args.session_rate, args.think_ms,
                          args.max_context, args.max_output, args.random_seed)
        write_json(plan, path)
        write_json(public_plan(plan), args.work / "public-serving-plan.json")
        print(f"Planned {len(plan['sessions'])} sessions, "
              f"{sum(len(s['requests']) for s in plan['sessions'])} requests, "
              f"{sum(p['blocks'] for p in plan['seed_prompts'])} historical KV pages", flush=True)
    elif args.phase == "audit":
        label = args.label or "superload"
        result = audit(args.work, superload_label=label)
        name = "summary.json" if label == "superload" else f"summary-{label}.json"
        write_json(result, args.work / name)
    else:
        asyncio.run(run(args, json.loads(path.read_bytes())))


if __name__ == "__main__":
    main()
