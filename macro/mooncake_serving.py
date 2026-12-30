"""Replay the official Mooncake Tool & Agent trace with the three SuperLoad mechanisms enabled."""

import argparse
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
from shutil import copy2
from statistics import mean
import subprocess
import sys
from tempfile import mkdtemp
from zipfile import ZipFile

from macro.bailian_results import replay_cohort, replay_metrics
from macro.mooncake_calibration import (
    CANDIDATES, LARGE_RELOAD_MIN_PAGES, SELECTION_SCHEMA, SHORT_RELOAD_PAGES, build_candidates,
    measure_cohorts, reload_cohorts, score_candidate, select_candidate,
)
from macro.sharegpt_serving import BLOCK_SIZE, public_plan, split_warmup
from superload.cli import write_json
from superload.dataset.prefix import TRACE_SHA256, TRACE_URL
from superload.integrations.prefix_store import page_keys
from superload.runtime import ReadChunkPolicy


REPO = Path(__file__).resolve().parents[1]
METHODS = ("superload", "bidaw", "strata-io", "lmcache")
SUPERLOAD_COMMIT = "499b4ff2903f91617d4f9771bcaf6ba0208b059c"
AIPERF_VERSION = "0.15.0"
TRACE_BLOCK_SIZE = 512
REFERENCE_ENTRY = "async/superload-async-piecewise-8k.json"
BASELINE_WINDOW_MS = 4 * 60_000
SELECTION_WINDOW_MS = 8 * 60_000
EVALUATION_WINDOW_MS = 8 * 60_000
QWEN3_CAPPED_WINDOW = (3_465_000, 3_507_000)
QWEN3_OUTPUT_CAP = 256
QWEN3_LOWEST_LOAD_REQUESTS = 1000
QWEN3_LOW_PRESSURE_REQUESTS = 500
QWEN3_LOW_PRESSURE_OUTPUT_CAP = 128
QWEN3_LOW_PRESSURE_PEAK_MS = 10_000
QWEN3_LONG_CONTEXT = {"rope_parameters": {
    "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768, "rope_theta": 1_000_000.0,
}}
RELOAD_CONFIG = {
    "io": "direct", "policy": "superload", "read_workers": 1,
    "share_reads": True, "share_h2d": True, "short_pages": SHORT_RELOAD_PAGES,
    "short_chunk_pages": SHORT_RELOAD_PAGES,
}


@dataclass(frozen=True)
class Profile:
    model: str
    context: int
    warmup: int
    timed: int
    baseline_commit: str
    graph_sizes: tuple[int, ...]
    max_seqs: int
    kv_mib: int
    batch_tokens: int
    baseline_read_workers: int | None
    read_lease: int
    seed_page_limit: int


PROFILES = {
    "qwen3-8b": Profile(
        "Qwen3-8B", 17408, 129, 543, "aa7f10361682970096fdbc99096ec823830025e9",
        (1, 2, 4, 8, 16, 32, 64, 128), 96, 32768, 12288, 256, 3600, 256,
    ),
    "deepseek-v2-lite": Profile(
        "DeepSeek-V2-Lite", 17408, 129, 543, "556fed773f2a514f1bbd382fc1bdf7907dba0b4f",
        (1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 26, 28, 30, 32, 64, 128, 256, 512, 1024,
         2048, 3072, 4096, 6144, 8192), 32, 6144, 17408, None, 300, 384,
    ),
    "glm-4.7-flash": Profile(
        "GLM-4.7-Flash", 8192, 8, 61, "1fa6d2b489afe58fe82688d8e0c3826d4d271e45",
        (4, 8, 12, 16, 64, 128, 256, 512, 1024), 16, 1024, 1024, 256, 3600, 420,
    ),
}


def capped_qwen3_profile(profile):
    return replace(profile, context=131072, timed=247, max_seqs=128, kv_mib=36864)


def select_capped_qwen3_requests(eligible, profile):
    start, end = QWEN3_CAPPED_WINDOW
    warmup = [(ordinal, row) for ordinal, row in eligible if row["timestamp"] < start][-profile.warmup:]
    timed = [(ordinal, row) for ordinal, row in eligible if start <= row["timestamp"] < end]
    if (len(warmup), len(timed)) != (profile.warmup, profile.timed):
        raise ValueError(f"Expected {profile.warmup} warmup and {profile.timed} timed requests in the Qwen3 window")
    return warmup + timed


def ranked_qwen3_windows(rows, profile, report, *, output_cap=None, peak_window_ms=None):
    timestamps = [row["timestamp"] for row in rows]
    if any(left > right for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError("Mooncake trace is not in timestamp order")
    excluded = []
    for source in (report["baseline"]["source"], report["source"]):
        after = source["after_timestamp_ms"]
        excluded.append((0 if after is None else after + 1, source["measured_window"]["end_ms_exclusive"]))
    warmup_rows = []
    token_prefix = [0]
    invalid_prefix = [0]
    for ordinal, row in enumerate(rows):
        output = row["output_length"]
        valid = row["input_length"] + output <= profile.context
        if output_cap is not None:
            output = min(output_cap, output)
        token_prefix.append(token_prefix[-1] + row["input_length"] + output)
        invalid_prefix.append(invalid_prefix[-1] + (not valid))
        if valid and not any(begin <= timestamps[ordinal] < end for begin, end in excluded):
            warmup_rows.append(ordinal)
    peak_ends = None if peak_window_ms is None else [
        bisect_left(timestamps, timestamp + peak_window_ms) for timestamp in timestamps
    ]
    candidates = []
    for start in range(len(rows) - profile.timed + 1):
        end = start + profile.timed
        duration_ms = timestamps[end - 1] - timestamps[start]
        if duration_ms <= 0 or invalid_prefix[start] != invalid_prefix[end]:
            continue
        warmup_end = bisect_left(warmup_rows, bisect_left(timestamps, timestamps[start]))
        if warmup_end < profile.warmup:
            continue
        warmup_start = warmup_end - profile.warmup
        if any(timestamps[warmup_rows[warmup_start]] < right and left <= timestamps[end - 1]
               for left, right in excluded):
            continue
        rate = Fraction((token_prefix[end] - token_prefix[start]) * 1000, duration_ms)
        peak = 0 if peak_ends is None else max(
            token_prefix[min(peak_ends[index], end)] - token_prefix[index]
            for index in range(start, end)
        )
        candidates.append((peak, rate, start, end, warmup_start, warmup_end))
    for peak, rate, start, end, warmup_start, warmup_end in sorted(candidates):
        warmup = [(i, rows[i]) for i in warmup_rows[warmup_start:warmup_end]]
        timed = [(i, rows[i]) for i in range(start, end)]
        yield rate, peak, warmup + timed


def build_plan(trace, profile, model, *, after_ms=None, window_ms=None, output_cap=None, selected_requests=None):
    from importlib.metadata import version

    from aiperf.common import random_generator
    from aiperf.common.tokenizer import Tokenizer
    from aiperf.dataset.generator.prompt import PromptGenerator

    if version("aiperf") != AIPERF_VERSION:
        raise ValueError(f"Expected aiperf=={AIPERF_VERSION}")
    content = trace.read_bytes()
    if sha256(content).hexdigest() != TRACE_SHA256:
        raise ValueError("Expected the published Mooncake FAST'25 toolagent_trace.jsonl")

    eligible = []
    trace_end_ms = 0
    for ordinal, line in enumerate(content.splitlines()):
        row = json.loads(line)
        trace_end_ms = max(trace_end_ms, row["timestamp"])
        if ((after_ms is None or row["timestamp"] > after_ms)
                and row["input_length"] + row["output_length"] <= profile.context):
            eligible.append((ordinal, row))
    measured_window = None
    if selected_requests is not None:
        selected = selected_requests
        start_ms = selected[profile.warmup][1]["timestamp"]
        measured_window = {"start_ms": start_ms, "end_ms_exclusive": selected[-1][1]["timestamp"] + 1}
        total = len(selected)
    elif output_cap is not None:
        selected = select_capped_qwen3_requests(eligible, profile)
        start_ms, end_ms = QWEN3_CAPPED_WINDOW
        measured_window = {"start_ms": start_ms, "end_ms_exclusive": end_ms}
        total = len(selected)
    elif window_ms is None:
        total = profile.warmup + profile.timed
        selected = eligible[:total]
        if len(selected) != total:
            raise ValueError(f"{len(selected)} eligible requests for {profile.model}, expected {total}")
    else:
        warmup = eligible[:profile.warmup]
        if len(eligible) <= len(warmup):
            raise ValueError(f"{profile.model}: no requests after the warmup")
        last_warmup = warmup[-1][1]["timestamp"]
        remaining = [(ordinal, row) for ordinal, row in eligible[len(warmup):]
                     if row["timestamp"] > last_warmup]
        if not remaining:
            raise ValueError(f"{profile.model}: no later timestamp after the warmup")
        start_ms = remaining[0][1]["timestamp"]
        end_ms = start_ms + window_ms
        if trace_end_ms < end_ms:
            raise ValueError(f"{profile.model}: the published trace ends before the full {window_ms} ms window")
        measured_window = {"start_ms": start_ms, "end_ms_exclusive": end_ms}
        selected = warmup + [(ordinal, row) for ordinal, row in remaining if row["timestamp"] < end_ms]
        total = len(selected)

    random_generator.init(42)
    tokenizer = Tokenizer.from_pretrained(str(model), resolve_alias=False)
    generator = PromptGenerator(prompts=None, prefix_prompts=None, tokenizer=tokenizer)
    # Use AIPerf's Mooncake hash-block reconstruction before text decoding.
    # The serving harness accepts token IDs, so there is no decode/encode round trip.
    generator._hash_id_corpus_rng.set_trace_id(TRACE_SHA256[:16])
    origin = selected[0][1]["timestamp"]
    jobs = []
    seed_candidates = {}
    interior_keys = set()
    keys_by_job = []
    for index, (ordinal, row) in enumerate(selected):
        input_length = row["input_length"]
        tokens = generator._build_token_sequence(input_length, row["hash_ids"], TRACE_BLOCK_SIZE)
        if len(tokens) != input_length:
            raise ValueError(f"AIPerf returned a different prompt length for Mooncake row {ordinal}")
        pages = (input_length - 1) // BLOCK_SIZE
        keys = page_keys(tokens, BLOCK_SIZE, pages)
        if index < profile.warmup and keys:
            seed_candidates.setdefault(keys[-1], {"blocks": pages, "token_ids": tokens[:pages * BLOCK_SIZE + 1]})
            interior_keys.update(keys[:-1])
        output_tokens = row["output_length"]
        if output_cap is not None and index >= profile.warmup:
            output_tokens = min(output_tokens, output_cap)
        jobs.append({
            "id": f"mooncake-{ordinal}",
            "trace_ordinal": index,
            "source_trace_ordinal": ordinal,
            "source_timestamp_ms": row["timestamp"],
            "arrival_ms": row["timestamp"] - origin,
            "output_tokens": output_tokens,
            "token_ids": tokens,
            "request_type": "toolagent",
            "trimmed_tokens": 0,
        })
        keys_by_job.append(keys)

    seeds = []
    seed_pages = 0
    seed_keys = set()
    for key, seed in seed_candidates.items():
        if key in interior_keys or seed_pages + seed["blocks"] > profile.seed_page_limit:
            continue
        seeds.append(seed)
        seed_pages += seed["blocks"]
        seed_keys.update(page_keys(seed["token_ids"], BLOCK_SIZE, seed["blocks"]))
    if seed_pages < 32:
        raise UnsuitableSnapshot(f"{profile.model}: {seed_pages} snapshot pages do not fit the archived seed setup")
    for job, keys in zip(jobs, keys_by_job, strict=True):
        job["blocks"] = sum(key in seed_keys for key in keys)
    if not any(job["blocks"] for job in jobs[profile.warmup:]):
        raise UnsuitableSnapshot("The timed trace has no reusable prefix in the warmup snapshot")

    return {
        "model": str(model),
        "dataset": "Mooncake FAST'25 Tool & Agent",
        "block_size": BLOCK_SIZE,
        "max_context": profile.context,
        "max_output": max(job["output_tokens"] for job in jobs),
        "arrival_mode": "trace",
        "time_scale": 1.0,
        "think_ms": 0,
        "trace_warmup_requests": profile.warmup,
        **({"timed_output_cap": output_cap} if output_cap is not None else {}),
        **({"hf_overrides": QWEN3_LONG_CONTEXT, "trace_timed_origin_ms": measured_window["start_ms"] - origin}
           if output_cap is not None or selected_requests is not None else {}),
        **({"measured_window": measured_window} if measured_window is not None else {}),
        "seed_page_limit": profile.seed_page_limit,
        "request_types": {"toolagent": total},
        # The release has no session IDs. The trace harness uses one request
        # per record and preserves cross-request reuse through its token IDs.
        "sessions": [{"record": job["trace_ordinal"], "conversation": job["id"],
                      "arrival_ms": job["arrival_ms"], "requests": [job]} for job in jobs],
        "seed_prompts": seeds,
    }


class UnsuitableSnapshot(ValueError):
    """The archived seed protocol cannot provision this replay window."""


def prepare(trace, key, model, work, *, after_ms=None, window_ms=None, output_cap=None,
            lowest_load_policy=None, low_pressure_500=False):
    profile = PROFILES[key]
    if output_cap is not None:
        profile = capped_qwen3_profile(profile)
    selection = None
    if lowest_load_policy is None:
        plan = build_plan(trace, profile, model, after_ms=after_ms, window_ms=window_ms, output_cap=output_cap)
    else:
        report, _ = load_frozen_selection(lowest_load_policy, key)
        timed_count = QWEN3_LOW_PRESSURE_REQUESTS if low_pressure_500 else QWEN3_LOWEST_LOAD_REQUESTS
        profile = replace(capped_qwen3_profile(profile), timed=timed_count)
        peak_window_ms = QWEN3_LOW_PRESSURE_PEAK_MS if low_pressure_500 else None
        if low_pressure_500:
            output_cap = QWEN3_LOW_PRESSURE_OUTPUT_CAP
        content = trace.read_bytes()
        if sha256(content).hexdigest() != TRACE_SHA256:
            raise ValueError("Expected the published Mooncake FAST'25 toolagent_trace.jsonl")
        rows = [json.loads(line) for line in content.splitlines()]
        candidates = ranked_qwen3_windows(rows, profile, report, output_cap=output_cap, peak_window_ms=peak_window_ms)
        for rank, (rate, peak, selected) in enumerate(candidates, 1):
            try:
                plan = build_plan(trace, profile, model, selected_requests=selected, output_cap=output_cap)
            except UnsuitableSnapshot:
                continue
            check_held_out_window(plan, report)
            timed = selected[profile.warmup:]
            arrivals = Counter()
            for _, row in timed:
                output = row["output_length"] if output_cap is None else min(row["output_length"], output_cap)
                arrivals[row["timestamp"] // 1000] += row["input_length"] + output
            selection = {"rank_before_snapshot_validation": rank, "tokens_per_second": float(rate),
                         "first_source_ordinal": timed[0][0], "last_source_ordinal": timed[-1][0],
                         "duration_ms": timed[-1][1]["timestamp"] - timed[0][1]["timestamp"],
                         "peak_tokens_per_utc_aligned_second": max(arrivals.values()),
                         "output_tokens": sum(s["requests"][0]["output_tokens"]
                                              for s in plan["sessions"][profile.warmup:]),
                         "reusable_requests": sum(s["requests"][0]["blocks"] > 0
                                                  for s in plan["sessions"][profile.warmup:])}
            if peak_window_ms is not None:
                selection.update(rolling_peak_window_ms=peak_window_ms, rolling_peak_tokens=peak)
            break
        if selection is None:
            raise ValueError(f"No eligible {timed_count}-request window with a reusable prefix snapshot")
    work.mkdir(parents=True, exist_ok=False)
    write_json(plan, work / "serving-plan.json")
    write_json(public_plan(plan), work / "public-serving-plan.json")
    timed = len(plan["sessions"]) - profile.warmup
    write_json({
        "trace_url": TRACE_URL,
        "selection": ("minimum rolling 10-second token arrival peak, then minimum average arrival rate, "
                      "among eligible consecutive 500-request windows using 128-token timed output caps"
                      if low_pressure_500 else
                      "lowest original input-plus-output token rate across eligible consecutive 1000-request windows"
                      if selection is not None else
                      "last 129 eligible warmup requests and all eligible requests in the fixed Qwen3 window"
                      if output_cap is not None else "first rows fitting the archived context limit, in published order"),
        **({"lowest_load_window": selection, "hf_overrides": plan["hf_overrides"]} if selection is not None else {}),
        **({"timed_output_cap": output_cap, "hf_overrides": plan["hf_overrides"]} if output_cap is not None else {}),
        "seed_selection": "first prefix leaves fitting the page budget, in warmup order",
        "after_timestamp_ms": after_ms,
        "measured_window": plan.get("measured_window"),
        "seed_page_limit": profile.seed_page_limit,
        "seed_pages": sum(seed["blocks"] for seed in plan["seed_prompts"]),
        "trace_block_tokens": TRACE_BLOCK_SIZE,
        "aiperf": AIPERF_VERSION,
        "aiperf_seed": 42,
        "warmup_requests": profile.warmup,
        "timed_requests": timed,
        "superload_commit": SUPERLOAD_COMMIT,
        "baseline_commit": profile.baseline_commit,
    }, work / "source.json")
    print(f"{profile.model}: {profile.warmup} warmup, {timed} timed in {work}", flush=True)


def export_runner(commit, root):
    destination = root / commit[:8]
    if not destination.exists():
        archive = subprocess.check_output(
            ["git", "archive", "--format=zip", commit, "--", "macro/*.py", "superload"], cwd=REPO)
        destination.mkdir(parents=True)
        with ZipFile(io.BytesIO(archive)) as source:
            source.extractall(destination)
    return destination


def adapt_qwen3_runner(runner, *, native=False):
    integration = Path("superload/integrations/qwen3_nz.py")
    source = (REPO / integration).read_bytes()
    (runner / integration).write_bytes(source)

    def replace_line(path, old, new):
        path = runner / path
        text = path.read_text(encoding="utf-8")
        if text.count(old) != 1:
            raise ValueError(f"Expected one Qwen3 long-context insertion point in {path}")
        path.write_text(text.replace(old, new), encoding="utf-8")

    serving = "macro/sharegpt_serving.py"
    warmup_lists = "        warm, measured = [], []\n"
    replace_line(serving, warmup_lists,
                 '        boundary = plan["trace_timed_origin_ms"]\n' + warmup_lists)
    engine = "    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(\n"
    replace_line(serving, engine, "    scheduler['hf_overrides'] = plan['hf_overrides']\n" + engine)
    engine_metadata = '    if gqa_nz:\n        result["engine_config"].update('
    replace_line(serving, engine_metadata,
                 '    result["engine_config"].update(hf_overrides=plan["hf_overrides"], '
                 'max_model_len=plan["max_context"])\n' + engine_metadata)
    if native:
        model_len = "            max_model_len=plan['max_context'],\n"
        replace_line("macro/native_serving.py", model_len, model_len +
                     "            hf_overrides=config['hf_overrides'],\n")
    return sha256(source).hexdigest()


def adapt_strata_runner(runner):
    files = ("macro/nz_strata_worker.py", "macro/strata.py",
             "superload/integrations/strata_vllm.py", "superload/integrations/strata_reload.py",
             "superload/integrations/strata_cache.py", "superload/integrations/strata_store.py")
    return copy_runner_files(runner, files)


def copy_runner_files(runner, files):
    hashes = {}
    for path in files:
        source = (REPO / path).read_bytes()
        (runner / path).write_bytes(source)
        hashes[path] = sha256(source).hexdigest()
    return hashes


def adapt_host_pool_runner(runner, *, superload):
    """Apply the shared-pool changes without replacing the frozen engine setup."""
    launcher = "macro/sharegpt_serving.py"
    connector = "superload/integrations/vllm_ascend.py"
    if superload:
        files = ("superload/runtime.py", "superload/integrations/reload_config.py", connector)
    else:
        files = ("superload/integrations/bidaw.py", "macro/lmcache_snapshot.py")
    hashes = copy_runner_files(runner, files)

    def replace(path, start, end, replacement=None):
        target = runner / path
        source = target.read_text(encoding="utf-8")
        if replacement is not None and replacement in source:
            hashes[path] = sha256(target.read_bytes()).hexdigest()
            return
        begin = source.index(start)
        stop = source.index(end, begin + len(start)) if end else begin + len(start)
        if replacement is None:
            current = (REPO / path).read_text(encoding="utf-8")
            current_start = current.index(start)
            current_stop = current.index(end, current_start + len(start))
            replacement = current[current_start:current_stop]
        updated = source[:begin] + replacement + source[stop:]
        target.write_bytes(updated.encode("utf-8"))
        hashes[path] = sha256(target.read_bytes()).hexdigest()

    transfer = "    transfer = KVTransferConfig(\n"
    condition = 'phase == "superload"' if superload else 'strata or policy == "bidaw"'
    config = f'    if {condition}:\n        reload_config["host_pool_pages"] = 84 + args.cache_pages\n'
    if superload:
        config += ('        reload_config["byte_staging"] = True\n'
                   '        reload_config.pop("host_cache_pages", None)\n')
        replace(launcher, '            row["reload_retry_bytes"]', '\n\ndef _attach_reload_attempt(')
        replace(launcher, '    if "host_ready_ms" in event:\n',
                '    if (row["storage_bytes"]')
    else:
        replace(connector, '                    self._options.get("io", "direct"),\n', None,
                '                    self._options.get("io", "direct"),\n'
                '                    host_pool_pages=self._options.get("host_pool_pages", 0),\n')
        lmcache = "macro/lmcache_serving.py"
        replace(lmcache, "def verify_snapshot_residency(", "def snapshot_metrics(")
        replace(lmcache, "    if args.snapshot:\n        prepared = json.loads(", "    else:\n        pages = 384")
        snapshot = "    mode.add_argument('--snapshot', type=Path, help='Output of --prepare-snapshot')\n"
        replace(lmcache, snapshot, None, snapshot +
                "    parser.add_argument('--host-pool-pages', type=int, default=116)\n"
                "    parser.add_argument('--allow-idle-prefetch-progress', action='store_true',\n"
                "                        help='let snapshot prefetch check for hits when no work is in flight')\n")
        replace(lmcache, "        'host_cache_payload_bytes':", "        'ssd_offload_enabled':")
        replace(lmcache, "    dump(args.output / 'lmcache.json', result)\n", None,
                "    if args.allow_idle_prefetch_progress:\n"
                "        result['allow_idle_prefetch_progress'] = True\n"
                "    dump(args.output / 'lmcache.json', result)\n")
        replace(lmcache, "            server_args += ['--l2-store-policy', 'skip_l1'", "        server_args += ['--l2-adapter'")
    replace(launcher, transfer, None, config + transfer)
    return hashes


def seed_args(key, profile):
    if key == "qwen3-8b":
        seed_kv_mib = profile.kv_mib if profile.context == 131072 else 6144
        return ["--qwen3-gqa-nz", "--max-num-seqs", "32", "--prefill-batch-tokens", "17408",
                "--kv-cache-memory-mib", str(seed_kv_mib), "--sync-scheduling"]
    if key == "glm-4.7-flash":
        return ["--mla-nz", "--max-num-seqs", "32", "--kv-cache-memory-mib", str(profile.kv_mib),
                "--sync-scheduling", "--native-nz-seed", "--nz-canonical-pages"]
    return ["--mla-nz", "--sync-scheduling"]


def replay_args(key, profile, method, scatter, connector_config):
    args = ["--device-prefix-cache", "--warmup-requests", str(profile.warmup),
            "--max-num-seqs", str(profile.max_seqs), "--decode-graph", "--piecewise-prefill-graph",
            "--decode-graph-sizes", *map(str, profile.graph_sizes)]
    if key == "qwen3-8b":
        args += ["--qwen3-gqa-nz"]
    else:
        args += ["--mla-nz", "--async-mla-nz"]
    if profile.baseline_read_workers is not None:
        args += ["--kv-cache-memory-mib", str(profile.kv_mib), "--prefill-batch-tokens",
                 str(profile.batch_tokens)]
        if method != "superload":
            args += ["--read-workers", str(profile.baseline_read_workers)]
    if key == "glm-4.7-flash":
        args += ["--reset-hbm-prefix-before-measurement"]
    if method == "bidaw":
        return args + ["--bidaw-arrival-prefetch"]
    if method == "strata-io":
        return args + ["--strata-io-only", "--strata-prefetch", "best_effort"]
    args += ["--warmup-hot-host-cache", "--superload-cache", "raw",
             "--superload-scatter-library", str(scatter), "--superload-async-scatter",
             "--superload-direct-pinned", "--trace-reload",
             "--kv-connector-extra-config", str(connector_config)]
    if key in ("deepseek-v2-lite", "glm-4.7-flash"):
        args += ["--early-mla-completion"]
    if key == "glm-4.7-flash":
        args += ["--nz-canonical-pages", "--nz-prefix-wait-ms", "500"]
    return args


def tuning_requests(plan):
    _, timed = split_warmup(public_plan(plan), plan["trace_warmup_requests"])
    return {row["id"]: (row["prompt_tokens"], row["output_tokens"], row["arrival_ms"])
            for session in timed for row in session["requests"]}


def read_tuning_replay(work, label, expected, settings):
    output = json.loads((work / f"{label}.json").read_bytes())
    effective = output["reload_config"]
    if output["label"] != label or any(effective.get(name) != value for name, value in settings.items()):
        raise ValueError(f"{label}: recorded connector configuration differs from the tuning configuration")
    (rows,) = output["trials"]
    if len(rows) != len(expected) or replay_cohort(rows) != expected:
        raise ValueError(f"{label}: timed requests differ from the tuning plan")
    return rows


def evaluate_selection(work, key, grid, measure, output, *, held_out=None):
    if (grid.get("short_reload_pages") != SHORT_RELOAD_PAGES
            or grid.get("large_reload_min_pages") != LARGE_RELOAD_MIN_PAGES):
        raise ValueError("candidate grid must be calibrated with the current reload page groups")
    fixed = {"chunk_pages": CANDIDATES[-1], "min_chunk_pages": None}
    reference = measure("fixed-reference", fixed)
    deadlines = grid["deadlines_ms"]
    groups = reload_cohorts(reference, require_both=False)
    report = {
        "schema": SELECTION_SCHEMA, "model_key": key, "selection_met_slo": False,
        "source": json.loads((work / "source.json").read_bytes()), "baseline": grid,
        "fixed_reference_cohorts": groups,
        "fixed_reference": measure_cohorts(reference, groups, deadlines), "runs": [],
    }
    if held_out is not None:
        report["held_out"] = held_out
    for index, parameters in enumerate(grid["candidates"], 1):
        tag = f"candidate-{index:02d}"
        rows = measure(tag, {"read_chunk_policy": parameters})
        report["runs"].append(score_candidate(tag, parameters, rows, deadlines))
        write_json(report, output)
    winner = select_candidate(report["runs"])
    report.update(selected=winner["tag"] if winner else None, selection_met_slo=winner is not None)
    if winner is not None:
        report["frozen_config"] = winner["config"]
    write_json(report, output)
    return report


def evaluation_identity(plan, model):
    timestamps = [session["requests"][0]["source_timestamp_ms"] for session in plan["sessions"]]
    return {"start_ms": min(timestamps), "last_ms": max(timestamps), "model_path": str(model),
            "trace_url": TRACE_URL}


def check_held_out_window(plan, report):
    start = min(session["requests"][0]["source_timestamp_ms"] for session in plan["sessions"])
    end = plan["measured_window"]["end_ms_exclusive"]
    for label, source in (("calibration", report["baseline"]["source"]), ("selection", report["source"])):
        after = source["after_timestamp_ms"]
        source_start = 0 if after is None else after + 1
        source_end = source["measured_window"]["end_ms_exclusive"]
        if start < source_end and source_start < end:
            raise ValueError(f"the held-out replay overlaps the policy's {label} window")


def score_saved_selection(run_dir, key, policy_dir):
    work = run_dir / "selection"
    plan = json.loads((work / "serving-plan.json").read_bytes())
    evaluation = json.loads((run_dir / "replay/serving-plan.json").read_bytes())
    model = Path(evaluation["model"]).resolve(strict=True)
    if model.name != PROFILES[key].model or Path(plan["model"]).resolve(strict=True) != model:
        raise ValueError("the saved replays do not match the requested model")
    grid = json.loads((run_dir / "calibration/candidate-grid.json").read_bytes())
    expected = tuning_requests(plan)

    def measure(label, extra):
        return read_tuning_replay(work, label, expected, RELOAD_CONFIG | extra)

    output = work / "selection-by-reload-pages.json"
    report = evaluate_selection(work, key, grid, measure, output,
                                held_out=evaluation_identity(evaluation, model))
    if not report["selection_met_slo"]:
        raise ValueError(f"{PROFILES[key].model}: no feasible candidate; see {output}")
    policy_path = policy_dir / f"{key}.json"
    if policy_path.exists():
        existing, _ = load_frozen_selection(policy_path, key)
        if existing != report:
            raise ValueError(f"{policy_path}: existing policy was frozen from a different selection")
    write_json(report, policy_path)
    print(f"{PROFILES[key].model}: {report['selected']} frozen to {policy_path}", flush=True)


def launch(args, key, work, *, policy=None, candidate_grid=None, completed_methods=(), batch_tokens=None):
    profile = PROFILES[key]
    plan = json.loads((work / "serving-plan.json").read_bytes())
    if completed_methods:
        if policy is None or completed_methods != METHODS[:len(completed_methods)] or "lmcache" in completed_methods:
            raise ValueError("Resume requires a frozen policy and a completed prefix of the non-LMCache methods")
        expected = tuning_requests(plan)
        for method in completed_methods:
            read_tuning_replay(work, f"{method}-1", expected, {"host_pool_pages": 116})
        if not (work / "prefix-store/kv.bin").is_file():
            raise ValueError("The original replay's KV snapshot is required to resume")
    long_context = "hf_overrides" in plan
    if long_context:
        if key != "qwen3-8b" or policy is None:
            raise ValueError("The long-context Qwen3 replay requires its frozen SuperLoad policy")
        profile = capped_qwen3_profile(profile)
    if batch_tokens is not None:
        if profile.baseline_read_workers is None or batch_tokens <= 0:
            raise ValueError("The batch token override requires a positive budget and an explicit engine profile")
        profile = replace(profile, batch_tokens=batch_tokens)
    root = Path(mkdtemp(prefix="runners-resumed-", dir=work)) if completed_methods else work / "runners"
    superload = export_runner(SUPERLOAD_COMMIT, root)
    baseline = None if policy is None else export_runner(profile.baseline_commit, root)
    pool_hashes = {"superload": adapt_host_pool_runner(superload, superload=True)}
    if baseline is not None:
        pool_hashes["baseline"] = adapt_host_pool_runner(baseline, superload=False)
    source_path = work / "source.json"
    write_json(json.loads(source_path.read_bytes()) | {"host_pool_source_sha256": pool_hashes}, source_path)
    if baseline is not None and "strata-io" not in completed_methods:
        source_path = work / "source.json"
        strata_hashes = adapt_strata_runner(baseline)
        write_json(json.loads(source_path.read_bytes()) | {"strata_source_sha256": strata_hashes}, source_path)
    connector_config = work / "superload-config.json"
    config = dict(RELOAD_CONFIG)
    if long_context:
        superload_nz = adapt_qwen3_runner(superload)
        baseline_nz = adapt_qwen3_runner(baseline, native=True)
        if superload_nz != baseline_nz:
            raise ValueError("The Qwen3 runners have different NZ paging implementations")
        source_path = work / "source.json"
        write_json(json.loads(source_path.read_bytes()) | {"qwen3_nz_sha256": superload_nz}, source_path)
    if policy is not None:
        config.update(read_workers=policy.read_workers, chunk_pages=policy.candidates[-1],
                      read_chunk_policy=policy.to_config())
        write_json(config, connector_config)
    base_env = os.environ | {"VLLM_WORKER_MULTIPROC_METHOD": "spawn", "HF_HUB_OFFLINE": "1",
                             "TRANSFORMERS_OFFLINE": "1"}
    # Do not import implementation modules from the invoking checkout.
    base_env.pop("PYTHONPATH", None)
    if key == "qwen3-8b":
        base_env.update(VLLM_USE_V2_MODEL_RUNNER="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if long_context:
        base_env.update(SUPERLOAD_QWEN3_NZ_PAGED_PREFILL="1", OMP_NUM_THREADS="4")
    if key == "glm-4.7-flash":
        base_env.update(XDG_CACHE_HOME=str(work / "cache"), VLLM_CACHE_ROOT=str(work / "cache/vllm"))
    guard = (
        "import os, sys; from pathlib import Path; "
        "from superload.hardware.preflight import require_idle; require_idle(Path(sys.argv[1])); "
        "os.execv(sys.executable, [sys.executable, '-u', *sys.argv[2:]])"
    )

    def call(name, source, command, *, check_python=None, env=None):
        argv = list(map(str, command))
        if check_python:
            preflight = work / "preflight" / name
            preflight.mkdir(parents=True, exist_ok=False)
            argv = [str(check_python), "-c", guard, str(preflight), *argv]
        print(f"{profile.model}: {name}", flush=True)
        with (work / "commands.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps({"stage": name, "cwd": str(source), "argv": argv}), file=log)
        subprocess.run(
            ["bash", "-c", 'set -e; source "$1"; shift; exec "$@"', "cann", str(args.cann_env), *argv],
            cwd=source, env=base_env if env is None else env, check=True,
        )

    build = args.read_chunk_policy_dir.parent / "builds" / superload.name
    scatter = build / "lib/libsuperload_scatter.so"
    if not scatter.is_file():
        call(f"configure-{superload.name}", superload, ["cmake", "-S", superload / "superload/hardware/kernels",
                                                        "-B", build, "-DSOC_VERSION=Ascend910B2",
                                                        "-DCMAKE_BUILD_TYPE=Release"])
        call(f"build-{superload.name}", superload, ["cmake", "--build", build, "--parallel", "1"])
    if not scatter.is_file():
        raise FileNotFoundError(scatter)

    seed_env = base_env | {"SUPERLOAD_QWEN3_NZ_PAGED_PREFILL": "0", "OMP_NUM_THREADS": "1"} if long_context else None
    if not completed_methods:
        call("seed", superload, ["-m", "macro.sharegpt_serving", "seed", "--work", work,
                                *seed_args(key, profile)], check_python=sys.executable, env=seed_env)
    if policy is None:
        expected = tuning_requests(plan)

        def measure(label, extra, env=None):
            settings_path = work / f"{label}-config.json"
            write_json(config | extra, settings_path)
            flags = replay_args(key, profile, "superload", scatter, settings_path)
            call(label, superload, ["-m", "macro.sharegpt_serving", "superload",
                                    "--work", work, "--label", label, *flags],
                 check_python=sys.executable, env=env)
            return read_tuning_replay(work, label, expected, config | extra)

        if candidate_grid is not None:
            return evaluate_selection(work, key, candidate_grid, measure, work / "selection.json")

        hooks = work / "read-observer"
        hooks.mkdir()
        (hooks / "mooncake_calibration.py").write_bytes(Path(__file__).with_name("mooncake_calibration.py").read_bytes())
        (hooks / "sitecustomize.py").write_text(
            "import os\nfrom mooncake_calibration import install_read_observer\n"
            "install_read_observer(os.environ['SUPERLOAD_MOONCAKE_READ_LOG'])\n", encoding="utf-8",
        )
        captured = []
        for pages in (CANDIDATES[-1], CANDIDATES[0]):
            tag = f"fixed-{pages}"
            env = base_env | {"PYTHONPATH": os.pathsep.join((str(hooks), str(superload))),
                              "SUPERLOAD_MOONCAKE_READ_LOG": str(work / f"reads-{tag}")}
            rows = measure(tag, {"chunk_pages": pages, "min_chunk_pages": None}, env)
            if pages == CANDIDATES[-1]:
                cohorts = reload_cohorts(rows)
                reference = measure_cohorts(rows, cohorts)
                if any("p99_ms" not in group for group in reference.values()):
                    raise ValueError("fixed 16-page baseline is missing cohort HBM-ready measurements")
            start_ns = min(row["client_submitted_ns"] for row in rows)
            for path in sorted(work.glob(f"reads-{tag}.*.jsonl")):
                with path.open(encoding="utf-8") as log:
                    for line in log:
                        read = json.loads(line)
                        if read["arrival_ns"] >= start_ns:
                            captured.append(read | {"replay": path.name})
        grid = build_candidates(captured)
        grid.update(source=json.loads((work / "source.json").read_bytes()), baseline_cohorts=cohorts,
                    baseline_measures=reference, deadlines_ms={key: row["p99_ms"] for key, row in reference.items()})
        write_json(grid, work / "candidate-grid.json")
        return grid
    outputs = {}
    checkpoint_dir = getattr(args, "checkpoint_dir", None)
    record_chunks = getattr(args, "lowest_load", False)
    if record_chunks and not completed_methods:
        hooks = work / "read-observer"
        hooks.mkdir()
        (hooks / "mooncake_calibration.py").write_bytes(Path(__file__).with_name("mooncake_calibration.py").read_bytes())
        (hooks / "sitecustomize.py").write_text(
            "import os\nfrom mooncake_calibration import install_read_observer\n"
            "install_read_observer(os.environ['SUPERLOAD_MOONCAKE_READ_LOG'])\n", encoding="utf-8",
        )
    for method in METHODS[:-1]:
        source = superload if method == "superload" else baseline
        label = f"{method}-1"
        result_path = work / f"{label}.json"
        if method in completed_methods:
            outputs[method] = [result_path]
            print(f"{profile.model}: keeping completed {label}", flush=True)
            continue
        flags = replay_args(key, profile, method, scatter, connector_config)
        observer_env = None
        if method == "superload" and record_chunks:
            observer_env = base_env | {"PYTHONPATH": os.pathsep.join((str(hooks), str(superload))),
                                       "SUPERLOAD_MOONCAKE_READ_LOG": str(work / "read-chunks")}
        call(label, source, ["-m", "macro.sharegpt_serving", method, "--work", work,
                             "--label", label, *flags], check_python=sys.executable, env=observer_env)
        if method == "superload":
            effective = json.loads(result_path.read_bytes())["reload_config"]
            expected = json.loads(connector_config.read_bytes())
            if (any(effective.get(name) != value for name, value in expected.items())
                    or not effective.get("device_scatter_library") or not effective.get("device_scatter_async")):
                raise ValueError(f"{label}: the recorded configuration differs from the complete SuperLoad setup")
        outputs[method] = [result_path]
        if checkpoint_dir is not None:
            copy2(result_path, checkpoint_dir / result_path.name)
            if method == "superload":
                for path in work.glob("read-chunks.*.jsonl"):
                    copy2(path, checkpoint_dir / path.name)

    # LMCache reads the current trace's SuperLoad seed positions and engine
    # settings using the same reference-archive API as the original replay.
    reference = work / "lmcache-reference.zip"
    with ZipFile(reference, "x") as archive:
        archive.write(work / "public-serving-plan.json", "public-serving-plan.json")
        archive.write(work / "prefix-store/manifest.json", "manifest.json")
        replay = json.loads(outputs["superload"][0].read_bytes())
        if key == "qwen3-8b":
            # The archived LMCache adapter uses this field to configure its own SSD workers.
            replay["reload_config"]["read_workers"] = profile.baseline_read_workers
        archive.writestr(REFERENCE_ENTRY, json.dumps(replay, ensure_ascii=False))
    if record_chunks:
        # LMCache builds its own snapshot from the plan and archived page index.
        (work / "prefix-store/kv.bin").unlink()
    common = ["-m", "macro.lmcache_serving", "--plan", work / "serving-plan.json", "--ssd",
              "--reference-archive", reference, "--load-failure-policy", "fail"]
    snapshot = work / "lmcache-seed"
    call("lmcache-seed", baseline, [*common, "--output", snapshot, "--prepare-snapshot"],
         check_python=args.lmcache_python)
    label = "lmcache-1"
    output = work / label
    flags = ["--snapshot", snapshot, "--read-lease-seconds", str(profile.read_lease),
             "--allow-idle-prefetch-progress"]
    if key == "qwen3-8b":
        flags += ["--blocking-lookup"]
    if key == "glm-4.7-flash":
        flags += ["--reset-hbm-prefix-before-measurement"]
    call(label, baseline, [*common, "--output", output, *flags], check_python=args.lmcache_python)
    if profile.baseline_read_workers is not None:
        log = (output / "server.log").read_text(encoding="utf-8", errors="replace")
        workers = {int(value) for value in re.findall(r"\bnum_read_workers=(\d+)\b", log)}
        if workers != {profile.baseline_read_workers}:
            raise ValueError(f"{label}: observed LMCache SSD workers {workers}, "
                             f"expected {profile.baseline_read_workers}")
    outputs["lmcache"] = [output / "lmcache.json"]
    if checkpoint_dir is not None:
        copy2(output / "lmcache.json", checkpoint_dir / "lmcache-1.json")
    summarize(work, plan, outputs)


def summarize(work, plan, outputs):
    expected = []
    for sessions in split_warmup(public_plan(plan), plan["trace_warmup_requests"]):
        expected.append({job["id"]: (job["prompt_tokens"], job["output_tokens"], job["arrival_ms"])
                         for session in sessions for job in session["requests"]})
    runs = {}
    engine = None
    graph_sizes = None
    for method, paths in outputs.items():
        runs[method] = []
        for path in paths:
            replay = json.loads(path.read_bytes())
            (warm,), (timed,) = replay["warmup_trials"], replay["trials"]
            if [replay_cohort(warm), replay_cohort(timed)] != expected:
                raise ValueError(f"{path}: requests, lengths or planned arrivals differ from the trace")
            config = dict(replay["engine_config"])
            if "hf_overrides" in plan:
                resolved = replay["resolved_engine_config"]
                if (config.get("hf_overrides") != plan["hf_overrides"]
                        or resolved["max_model_len"] != plan["max_context"]
                        or resolved["max_num_batched_tokens"] != config["max_num_batched_tokens"]):
                    raise ValueError(f"{path}: Qwen3 long-context configuration differs from the replay plan")
            sizes = config.pop("decode_graph_sizes", None)
            if engine is None:
                engine = config
                graph_sizes = sizes
            elif config != engine:
                raise ValueError(f"{path}: engine configuration differs")
            if sizes is not None and sizes != graph_sizes:
                raise ValueError(f"{path}: graph capture sizes differ")
            runs[method].append({"source": str(path.relative_to(work)),
                                 "metrics": replay_metrics(timed, tail_percentile=99)})
    metrics = {
        method: {name: mean(run["metrics"][name] for run in rounds) for name in rounds[0]["metrics"]}
        for method, rounds in runs.items()
    }
    engine["decode_graph_sizes"] = graph_sizes
    result = {"model": plan["model"], "workload": plan["dataset"], "engine_config": engine,
              "runs": runs, "metrics": metrics}
    if "measured_window" in plan:
        result["measured_window"] = plan["measured_window"]
    if "timed_output_cap" in plan:
        result["timed_output_cap"] = plan["timed_output_cap"]
    if (work / "read-observer/sitecustomize.py").exists():
        replay = json.loads(outputs["superload"][0].read_bytes())
        start_ns = min(row["client_submitted_ns"] for row in replay["trials"][0])
        sizes, disk_sizes, reasons = Counter(), Counter(), Counter()
        for path in sorted(work.glob("read-chunks.*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row["arrival_ns"] >= start_ns and row["chunk_decision"] is not None:
                    sizes[row["pages"]] += 1
                    reasons[row["chunk_decision"]] += 1
                    if row["storage_bytes"] > 0:
                        disk_sizes[row["pages"]] += 1
        result["superload_read_chunks"] = {"dynamic_pages": dict(sorted(sizes.items())),
                                           "dynamic_pages_with_ssd_reads": dict(sorted(disk_sizes.items())),
                                           "decisions": dict(reasons)}
    write_json(result, work / "summary.json")


def load_frozen_selection(path, model_key):
    report = json.loads(path.read_bytes())
    if (not isinstance(report, dict) or report.get("schema") != SELECTION_SCHEMA
            or report.get("model_key") != model_key
            or not report.get("selection_met_slo")
            or report["baseline"].get("short_reload_pages") != SHORT_RELOAD_PAGES
            or report["baseline"].get("large_reload_min_pages") != LARGE_RELOAD_MIN_PAGES):
        raise ValueError("expected a policy calibrated with the current reload page groups; "
                         "use a fresh policy directory to tune")
    winner = select_candidate(report["runs"])
    if (winner is None or report["selected"] != winner["tag"]
            or report["frozen_config"] != winner["config"]):
        raise ValueError("the frozen policy does not match the recorded selection")
    return report, ReadChunkPolicy.from_config(report["frozen_config"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    plan = mode.add_parser("plan", help="prepare one model's replay inputs without an NPU")
    plan.add_argument("trace", type=Path)
    plan.add_argument("--model", choices=PROFILES, required=True)
    plan.add_argument("--model-path", type=Path, required=True)
    plan.add_argument("--work", type=Path, required=True)
    plan.add_argument("--after-ms", type=int, help="select records strictly after this published timestamp")
    plan.add_argument("--window-ms", type=int,
                      choices=tuple(sorted({BASELINE_WINDOW_MS, SELECTION_WINDOW_MS, EVALUATION_WINDOW_MS})),
                      help="measure the full published time window after warmup")
    plan.add_argument("--output-cap", type=int, choices=(QWEN3_OUTPUT_CAP,),
                      help="prepare the Qwen3-8B 247-request BF16 NZ window with a timed output cap")
    plan.add_argument("--lowest-load-policy", type=Path,
                      help="pick the lowest-load contiguous 1000-request Qwen3 window outside this policy's training data")
    plan.add_argument("--low-pressure-500", action="store_true",
                      help="use 500 requests, cap timed outputs at 128 tokens, and minimize the 10-second arrival peak")
    score = mode.add_parser("score", help="select and freeze a policy from a completed tuning run")
    score.add_argument("run_dir", type=Path)
    score.add_argument("--model", choices=PROFILES, required=True)
    score.add_argument("--read-chunk-policy-dir", type=Path, required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("trace", type=Path)
    common.add_argument("--model", choices=("all", *PROFILES), default="all")
    common.add_argument("--models-root", type=Path, default=Path("/models"))
    common.add_argument("--aiperf-python", type=Path, required=True)
    common.add_argument("--read-chunk-policy-dir", type=Path, required=True,
                        help="directory for the selected <model-key>.json policies and build cache")
    common.add_argument("--work-root", type=Path, default=Path("/tmp"),
                        help="existing Direct I/O replay directory for the MLA models")
    common.add_argument("--cann-env", type=Path, default=Path("/usr/local/Ascend/ascend-toolkit/set_env.sh"))
    common.add_argument("--qwen-ssd-root", type=Path, help="Direct I/O replay directory for Qwen3-8B")
    common.add_argument("--baseline-after-ms", type=int, help="published trace timestamp before the baseline warmup")
    common.add_argument("--selection-after-ms", type=int, help="published trace timestamp before the selection warmup")
    mode.add_parser("tune", parents=[common], help="select and freeze one policy per model without main evaluation")
    run = mode.add_parser("run", parents=[common], help="tune as needed and replay the four systems on one NPU")
    run.add_argument("--lmcache-python", type=Path, required=True)
    run.add_argument("--evaluation-after-ms", type=int,
                     help="replay an independent eight-minute window after this timestamp using a frozen policy")
    run.add_argument("--output-cap", type=int, choices=(QWEN3_OUTPUT_CAP,),
                     help="replay the Qwen3-8B 247-request BF16 NZ window using the frozen policy")
    run.add_argument("--lowest-load", action="store_true",
                     help="replay the lowest-load contiguous 1000-request Qwen3 window at native output lengths")
    args = parser.parse_args()
    capped = getattr(args, "output_cap", None) is not None
    if capped and args.model != "qwen3-8b":
        parser.error("--output-cap requires --model qwen3-8b")
    if args.mode == "plan":
        if args.low_pressure_500 and args.lowest_load_policy is None:
            parser.error("--low-pressure-500 requires --lowest-load-policy")
        if args.lowest_load_policy is not None and (args.model != "qwen3-8b" or capped):
            parser.error("--lowest-load-policy requires Qwen3-8B with uncapped outputs")
        if (capped or args.lowest_load_policy is not None) and (args.after_ms is not None or args.window_ms is not None):
            parser.error("the selected replay mode does not accept explicit timestamps")
        prepare(args.trace.resolve(), args.model, args.model_path.resolve(), args.work.resolve(),
                after_ms=args.after_ms, window_ms=args.window_ms, output_cap=args.output_cap,
                lowest_load_policy=args.lowest_load_policy, low_pressure_500=args.low_pressure_500)
        return
    if args.mode == "score":
        score_saved_selection(args.run_dir.resolve(strict=True), args.model, args.read_chunk_policy_dir.resolve())
        return
    models = PROFILES if args.model == "all" else (args.model,)
    lowest_load = getattr(args, "lowest_load", False)
    if lowest_load and (args.model != "qwen3-8b" or capped):
        parser.error("--lowest-load requires Qwen3-8B with uncapped outputs")
    if args.model == "all" and (args.baseline_after_ms is not None or args.selection_after_ms is not None):
        parser.error("explicit tuning timestamps require one model")
    if "qwen3-8b" in models and args.qwen_ssd_root is None:
        parser.error("Qwen3-8B requires --qwen-ssd-root")
    if (capped or lowest_load) and any(getattr(args, name) is not None for name in
                                       ("baseline_after_ms", "selection_after_ms", "evaluation_after_ms")):
        parser.error("the selected replay mode uses an existing frozen policy and does not accept explicit timestamps")
    policies = {}
    args.read_chunk_policy_dir = args.read_chunk_policy_dir.resolve()
    args.read_chunk_policy_dir.mkdir(parents=True, exist_ok=True)
    for key in models:
        path = args.read_chunk_policy_dir / f"{key}.json"
        if not path.exists():
            continue
        try:
            policies[key] = load_frozen_selection(path, key)
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(f"{path}: {error}")
    if args.mode == "run":
        args.lmcache_python = args.lmcache_python.absolute()
        if (capped or lowest_load) and "qwen3-8b" not in policies:
            parser.error("this replay requires a frozen qwen3-8b.json in --read-chunk-policy-dir")
        if args.evaluation_after_ms is not None and any(key not in policies for key in models):
            parser.error("--evaluation-after-ms requires a frozen policy for every selected model")
    args.cann_env = args.cann_env.resolve(strict=True)
    aiperf_python = args.aiperf_python.absolute()
    trace = args.trace.resolve(strict=True)
    model_paths = {key: (args.models_root / PROFILES[key].model).resolve(strict=True) for key in models}
    for key, model in model_paths.items():
        policy_path = args.read_chunk_policy_dir / f"{key}.json"
        if args.mode == "tune" and key in policies:
            print(f"{PROFILES[key].model}: frozen policy already exists at {policy_path}", flush=True)
            continue
        parent = (args.qwen_ssd_root if key == "qwen3-8b" else args.work_root).resolve(strict=True)
        run_dir = Path(mkdtemp(prefix=f"superload-{key}-mooncake-", dir=parent))
        work = run_dir / "replay"
        plan_command = [str(aiperf_python), "-m", "macro.mooncake_serving", "plan", str(trace),
                        "--model", key, "--model-path", str(model)]
        evaluation_command = [*plan_command, "--work", str(work)]
        evaluation_after = getattr(args, "evaluation_after_ms", None)
        if evaluation_after is not None:
            evaluation_command += ["--after-ms", str(evaluation_after), "--window-ms", str(EVALUATION_WINDOW_MS)]
        if capped:
            evaluation_command += ["--output-cap", str(args.output_cap)]
        if lowest_load:
            evaluation_command += ["--lowest-load-policy", str(policy_path)]
        subprocess.run(evaluation_command, cwd=REPO, check=True)
        evaluation = json.loads((work / "serving-plan.json").read_bytes())
        held_out = evaluation_identity(evaluation, model)
        if key not in policies:
            baseline_after = held_out["last_ms"] if args.baseline_after_ms is None else args.baseline_after_ms
            if baseline_after < held_out["last_ms"]:
                raise ValueError("the baseline warmup must start after the held-out plan")
            calibration = run_dir / "calibration"
            subprocess.run([*plan_command, "--work", str(calibration), "--after-ms", str(baseline_after),
                            "--window-ms", str(BASELINE_WINDOW_MS)],
                           cwd=REPO, check=True)
            grid = launch(args, key, calibration)
            # The baseline plan, manifest and observations are enough to reconstruct the snapshot.
            (calibration / "prefix-store" / "kv.bin").unlink(missing_ok=True)
            selection = run_dir / "selection"
            end_ms = grid["source"]["measured_window"]["end_ms_exclusive"]
            selection_after = end_ms - 1 if args.selection_after_ms is None else args.selection_after_ms
            if selection_after < end_ms - 1:
                raise ValueError("the selection warmup must start after the baseline window")
            subprocess.run([*plan_command, "--work", str(selection), "--after-ms", str(selection_after),
                            "--window-ms", str(SELECTION_WINDOW_MS)],
                           cwd=REPO, check=True)
            report = launch(args, key, selection, candidate_grid=grid)
            report["held_out"] = held_out
            write_json(report, selection / "selection.json")
            (selection / "prefix-store" / "kv.bin").unlink(missing_ok=True)
            if not report["selection_met_slo"]:
                raise ValueError(f"{PROFILES[key].model}: no feasible candidate; see {selection / 'selection.json'}")
            write_json(report, policy_path)
            policies[key] = load_frozen_selection(policy_path, key)
            print(f"{PROFILES[key].model}: {report['selected']} frozen to {policy_path}", flush=True)
        report, policy = policies[key]
        if capped or lowest_load:
            if report["held_out"]["trace_url"] != held_out["trace_url"]:
                raise ValueError(f"{policy_path}: frozen policy belongs to a different trace")
            check_held_out_window(evaluation, report)
        elif evaluation_after is not None:
            if any(report["held_out"][field] != held_out[field] for field in ("model_path", "trace_url")):
                raise ValueError(f"{policy_path}: frozen policy belongs to a different model or trace")
            check_held_out_window(evaluation, report)
        elif report["held_out"] != held_out:
            raise ValueError(f"{policy_path}: frozen policy was selected against a different held-out plan")
        if args.mode == "run":
            launch(args, key, work, policy=policy)


if __name__ == "__main__":
    main()
