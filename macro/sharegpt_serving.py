"""Replay consecutive ShareGPT sessions with natural-length model responses."""

import argparse
import asyncio
import hashlib
import json
import random
import time
from itertools import islice
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from macro import libra as libra_benchmark
from macro import strata as strata_benchmark
from superload.cli import positive, write_json
from superload.integrations.prefix_store import PrefixStore, prefix_key
from superload.schemes.libra import IMPLEMENTATION as LIBRA_IMPLEMENTATION, RELOAD_BUFFERS


BLOCK_SIZE = 128
PUBLISHED_RESULTS = Path(__file__).resolve().parent / "results" / "sharegpt-progressive-six-2026-12-06"
SERVING_METHODS = ("fifo", "chunk-rr", "bidaw", "strata-io", "libra", "superload")
SUPERLOAD_CHUNK_PAGES = 8
SUPERLOAD_MIN_CHUNK_PAGES = 2
SUPERLOAD_SHORT_CHUNK_PAGES = 6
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


def cache_settings(method, store, budget, *, disk_hrrn_only=False):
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
    if method == "superload":
        return {"parity_pairs": pairs, "parity_xor": "numpy", "anchor_ttl_ms": 50,
                "parity_reuse_staging": True, "parity_keep_for_pending": True}
    if method == "strata-io":
        return {"strata_cache_pages": count}
    return {"cached_pages": [second for _, second in pairs]}


def public_plan(plan):
    return {key: value for key, value in plan.items() if key not in ("seed_prompts", "sessions")} | {
        "seed_prefixes": len(plan["seed_prompts"]),
        "seed_pages": sum(item["blocks"] for item in plan["seed_prompts"]),
        "sessions": [{**session, "requests": [
            {key: value for key, value in item.items() if key != "token_ids"}
            | {"prompt_tokens": len(item["token_ids"])} for item in session["requests"]]}
            for session in plan["sessions"]],
    }


async def generate(engine, params, job, request_id, start_ns, arrival_ms):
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
    return {"request_id": request_id, "blocks": job["blocks"], "cached_tokens": cached,
            "planned_arrival_ms": arrival_ms, "arrival_ms": (submitted - start_ns) / 1e6,
            "ttft_ms": (first - submitted) / 1e6, "finished_ms": (finished - start_ns) / 1e6,
            "output_tokens": len(tokens), "first_token_id": tokens[0],
            "token_ms": token_ms,
            "output_sha256": hashlib.sha256(str(tokens).encode("ascii")).hexdigest()}


async def replay(engine, params, plan, sessions, label, *, bidaw=False):
    start = time.perf_counter_ns()

    async def session_requests(session):
        rows = []
        arrival = session["arrival_ms"]
        session_params = params
        if bidaw:
            session_params = params.clone()
            session_params.extra_args = {**(params.extra_args or {}),
                                         "bidaw_session_id": f"{label}-s{session['record']}"}
        for request in session["requests"]:
            row = await generate(engine, session_params, request, f"{label}-{request['id']}", start, arrival)
            row.update(case_id=request["id"], session=session["record"], prompt_tokens=len(request["token_ids"]))
            rows.append(row)
            arrival = (time.perf_counter_ns() - start) / 1e6 + plan["think_ms"]
        return rows

    groups = await asyncio.gather(*(session_requests(session) for session in sessions))
    return [row for group in groups for row in group]


def read_events(path):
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
        else:
            raise ValueError(f"duplicate request IDs in {path.name}")
    return events


def load_event(events, request_id):
    matches = [event for key, event in events.items() if key == request_id or key.startswith(request_id + "-")]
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


def attach_loads(rows, events, configs, store, verify=False, *, strata=False):
    by_case = {job["id"]: job for session in configs for job in session["requests"]}
    for row in rows:
        job = by_case[row["case_id"]]
        extent = store.match(job["token_ids"])
        blocks = extent.blocks if extent else 0
        amount = blocks * store.page_bytes
        row.update(blocks=blocks, kv_bytes=amount, storage_bytes=0, recovered_pages=0, cached_pages=0,
                   kv_ready_ms=None)
        if strata:
            strata_benchmark.attach_strata_load(
                row, strata_event(events, row["request_id"]), store.page_bytes, verify=verify)
            continue
        if blocks:
            event = load_event(events, row["request_id"])
            if event["bytes"] != amount:
                raise RuntimeError(f"incorrect KV reload for {row['request_id']}")
            if verify and event.get("verified_device_bytes") != amount:
                raise RuntimeError(f"incorrect HBM warmup readback for {row['request_id']}")
            row.update(kv_ready_ms=event["ready_ms"], **{name: event[name] for name in
                        ("storage_bytes", "cached_pages", "recovered_pages", "host_cache_ns",
                         "read_calls", "disk_ns", "upload_ns")})
            if "host_ready_ms" in event:
                row["host_ready_ms"] = event["host_ready_ms"]
            if row["storage_bytes"] + (row["cached_pages"] + row["recovered_pages"]) * store.page_bytes != amount:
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


def audit(work):
    plan = json.loads((work / "public-serving-plan.json").read_bytes())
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
    for method in SERVING_METHODS:
        data = json.loads((work / f"{method}.json").read_bytes())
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
        if method == "superload":
            if not (config.get("parity_reuse_staging") and config.get("parity_keep_for_pending")):
                raise ValueError("the SuperLoad run did not enable both parity retention options")
            uncoded_cache_pages.add(tuple(peer for _, peer in config["parity_pairs"]))
        elif not (dynamic_bidaw or dynamic_strata):
            uncoded_cache_pages.add(tuple(config["cached_pages"]))
        if config["buffer_pages"] * config["buffer_count"] != 84 or data["phase"] != method:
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
    return {"model": Path(plan["model"]).name, "sessions": len(plan["sessions"]),
            "dataset": plan["dataset"], "requests_per_replay": len(expected), "context": plan["max_context"],
            "output_limit": plan["max_output"], "session_rate": plan["session_rate"], "think_ms": plan["think_ms"],
            "trimmed_requests": sum(job["trimmed_tokens"] > 0 for job in expected.values()),
            "cache_pages": cache_page_counts.pop(), "page_bytes": manifest["page_bytes"], "repeats": repeats,
            "metrics": metrics}


def audit_archive(path):
    with TemporaryDirectory(prefix="superload-serving-") as directory, ZipFile(path) as archive:
        work = Path(directory)
        for name in ("public-serving-plan.json", "manifest.json", *(f"{method}.json" for method in SERVING_METHODS)):
            (work / name).write_bytes(archive.read(name))
        return audit(work)


async def run(args, plan):
    import vllm
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM

    phase = args.phase
    seed = phase == "seed"
    work = args.work.resolve()
    label = args.label or phase
    telemetry = work / f"{label}-loads.jsonl"
    result_path = work / f"{label}.json"
    if telemetry.exists() or result_path.exists():
        raise FileExistsError(label)
    model = plan["model"]
    store_path = work / "prefix-store"
    store = None
    reload_config = {}
    policy = "superload"
    if not seed:
        metadata = json.loads((store_path / "manifest.json").read_bytes())
        store = PrefixStore(store_path, model=metadata["model"], block_size=BLOCK_SIZE)
        policy, chunk, capacity, slots = CONNECTOR_COMPARISON[phase]
        cache = cache_settings(phase, store, args.cache_pages, disk_hrrn_only=args.bidaw_disk_hrrn_only)
        if "bidaw_cache_pages" in cache:
            policy = "bidaw"
        reload_config = {"chunk_pages": chunk, "buffer_pages": capacity, "buffer_count": slots, **cache}
        if phase == "superload":
            if args.first_chunk_pages is None and args.tail_chunk_pages is None:
                largest = args.chunk_pages or SUPERLOAD_CHUNK_PAGES
                reload_config.update(
                    chunk_pages=largest,
                    min_chunk_pages=args.min_chunk_pages or min(SUPERLOAD_MIN_CHUNK_PAGES, largest),
                    short_chunk_pages=args.short_chunk_pages or SUPERLOAD_SHORT_CHUNK_PAGES,
                )
            else:
                reload_config.update({name: value for name, value in (
                    ("chunk_pages", args.chunk_pages), ("short_chunk_pages", args.short_chunk_pages),
                    ("first_chunk_pages", args.first_chunk_pages), ("tail_chunk_pages", args.tail_chunk_pages),
                ) if value is not None})

    strata = policy == "strata"
    scheduler = {}
    if strata:
        options, scheduler = strata_benchmark.configuration(args)
        reload_config.update(options, implementation="strata")
    elif phase == "libra":
        batch_stats = work / f"{label}-batches.jsonl" if args.libra_batch_stats else None
        scheduler = libra_benchmark.scheduler_args(args.libra_tbt_ms, batch_stats)
        reload_config.update(implementation=LIBRA_IMPLEMENTATION, libra_tbt_ms=args.libra_tbt_ms)
    transfer = KVTransferConfig(
        kv_connector="StrataConnector" if strata else "SuperLoadConnector", kv_role="kv_both",
        kv_connector_module_path=strata_benchmark.CONNECTOR_MODULE if strata else "superload.integrations.vllm_ascend",
        kv_connector_extra_config={"path": str(store_path), "mode": "seed" if seed else "load",
                                   "policy": policy, "io": "direct", "short_pages": 6,
                                   "stats_path": str(telemetry), "max_requests": 256,
                                   "verify_id_prefix": f"{label}-warm-", **reload_config},
    )
    compilation = {"cudagraph_mode": "FULL_DECODE_ONLY"} if args.decode_graph else {}
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=model, tensor_parallel_size=1, dtype="bfloat16", enforce_eager=not args.decode_graph,
        block_size=BLOCK_SIZE, enable_prefix_caching=strata, max_model_len=plan["max_context"],
        max_num_batched_tokens=plan["max_context"], max_num_seqs=args.max_num_seqs,
        kv_cache_memory_bytes=6 << 30, kv_transfer_config=transfer, compilation_config=compilation, **scheduler,
    ))
    result = {"phase": phase, "label": label, "vllm_version": vllm.__version__, "reload_config": reload_config,
              "engine_config": {"max_num_seqs": args.max_num_seqs, "decode_graph": args.decode_graph}}
    try:
        if seed:
            # Only materialize already-observed history. This phase contributes no serving samples.
            params = SamplingParams(max_tokens=1, temperature=0, output_kind=RequestOutputKind.DELTA)
            for i, job in enumerate(plan["seed_prompts"]):
                await generate(engine, params, job, f"seed-{i}", time.perf_counter_ns(), 0)
            result["seeded_prefixes"] = len(plan["seed_prompts"])
        else:
            params = SamplingParams(max_tokens=plan["max_output"], temperature=0, ignore_eos=False,
                                    output_kind=RequestOutputKind.DELTA)
            warm = next(s for s in plan["sessions"] if any(j["blocks"] for j in s["requests"]))
            if strata:
                job = next(job for job in warm["requests"] if job["blocks"])
                row = await generate(engine, params, job, f"{label}-warm-{job['id']}", time.perf_counter_ns(), 0)
                warm_rows = [{**row, "case_id": job["id"]}]
            else:
                warm_rows = await replay(engine, params, {**plan, "think_ms": 0}, [{**warm, "arrival_ms": 0}],
                                         f"{label}-warm", bidaw=policy == "bidaw")
            trials = []
            for n in range(args.repeat):
                trials.append(await replay(engine, params, plan, plan["sessions"], f"{label}-run-{n}",
                                           bidaw=policy == "bidaw"))
                print(f"{label} replay {n + 1}/{args.repeat} finished", flush=True)
    finally:
        engine.shutdown()
    if not seed:
        events = read_events(telemetry)
        attach_loads(warm_rows, events, plan["sessions"], store, verify=True, strata=strata)
        for rows in trials:
            attach_loads(rows, events, plan["sessions"], store, strata=strata)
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
    parser.add_argument("--work", required=True, type=Path)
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
    parser.add_argument("--bidaw-disk-hrrn-only", action="store_true",
                        help="replay the historical Bidaw sorting-only configuration")
    parser.add_argument("--max-num-seqs", type=positive, default=32)
    parser.add_argument("--decode-graph", action="store_true")
    parser.add_argument("--chunk-pages", type=positive, help="maximum SuperLoad chunk size in pages")
    parser.add_argument("--min-chunk-pages", type=positive, help="minimum progressive chunk size in pages")
    parser.add_argument("--short-chunk-pages", type=positive)
    parser.add_argument("--first-chunk-pages", type=positive, help="first chunk size for legacy replays")
    parser.add_argument("--tail-chunk-pages", type=positive, help="tail chunk size for legacy replays")
    parser.add_argument("--repeat", type=positive, default=1)
    parser.add_argument("--label")
    strata_benchmark.add_arguments(parser)
    libra_benchmark.add_arguments(parser)
    args = parser.parse_args()
    if args.bidaw_disk_hrrn_only and args.phase != "bidaw":
        parser.error("--bidaw-disk-hrrn-only applies to the Bidaw replay")
    if args.phase != "superload" and any((args.chunk_pages, args.min_chunk_pages, args.short_chunk_pages,
                                          args.first_chunk_pages, args.tail_chunk_pages)):
        parser.error("chunk overrides apply to SuperLoad")
    if args.min_chunk_pages is not None:
        if args.first_chunk_pages is not None or args.tail_chunk_pages is not None:
            parser.error("--min-chunk-pages cannot be combined with legacy first or tail chunk overrides")
        if args.min_chunk_pages > (args.chunk_pages or SUPERLOAD_CHUNK_PAGES):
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
        write_json(audit(args.work), args.work / "summary.json")
    else:
        asyncio.run(run(args, json.loads(path.read_bytes())))


if __name__ == "__main__":
    main()
