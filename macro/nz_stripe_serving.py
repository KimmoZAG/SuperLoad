"""Compare vLLM-Ascend MLA NZ serving under controlled partial slot reuse."""

import argparse
import asyncio
import json
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from uuid import uuid4

from macro import libra, strata
from macro.sharegpt_serving import (
    CONNECTOR_COMPARISON, generate, load_event, read_conversations, read_events, strata_event, summarize,
)
from superload.cli import positive, write_json
from superload.integrations.nz_stripes import FirstStripe, NATIVE_LAYOUT


BLOCK_TOKENS = 128
STRIPE_TOKENS = 32
BASELINES = ("fifo", "chunk-rr", "strata-io", "libra", "bidaw")


def make_plan(dataset, model):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    for i, row in enumerate(read_conversations(dataset)):
        for message in row["conversations"]:
            if message["from"] != "human":
                continue
            candidates = tokenizer.encode(message["value"], add_special_tokens=True)
            if len(candidates) > BLOCK_TOKENS:
                return {"record": i, "prompt": candidates[:BLOCK_TOKENS + 1],
                        "churn": candidates[-3:]}
    raise ValueError("the dataset contains no eligible prompt")


def build_nz_snapshot(work, *, nd_name="nd-store", nz_name="nz-store", in_place=False):
    import numpy as np

    nd = work / nd_name
    manifest = json.loads((nd / "manifest.json").read_bytes())
    layout = manifest["layout"]
    stripe = FirstStripe(BLOCK_TOKENS, STRIPE_TOKENS, tuple(plane[3] for plane in layout))
    nz = work / nz_name
    nz.mkdir()
    for entry in layout:
        _, shape, dtype, width = entry
        if dtype != "torch.bfloat16" or shape[:2] != [BLOCK_TOKENS, 1] or width != 2 * BLOCK_TOKENS * shape[-1]:
            raise ValueError("the snapshot is not standard BF16 MLA ND")
        entry.append(NATIVE_LAYOUT)
    source_file = nd / "kv.bin"
    native_file = nz / "kv.bin"
    if in_place:
        # Move the generated ND file out of its manifest before changing its layout.
        source_file = source_file.rename(nz / "kv.converting")
    with ExitStack() as stack:
        source = stack.enter_context(source_file.open("r+b" if in_place else "rb"))
        native = source if in_place else stack.enter_context(native_file.open("wb"))
        sidecar = stack.enter_context((nz / "first-stripes.bin").open("wb"))
        count = sum(item["blocks"] for item in manifest["prefixes"].values())
        for _ in range(count):
            planes = []
            for width in stripe.plane_bytes:
                raw = source.read(width)
                if len(raw) != width:
                    raise ValueError("truncated ND snapshot")
                planes.append(np.frombuffer(raw, dtype=np.uint16).reshape(BLOCK_TOKENS, -1, 16)
                              .transpose(1, 0, 2).tobytes())
            page = b"".join(planes)
            if in_place:
                source.seek(-len(page), 1)
            native.write(page)
            sidecar.write(stripe.pack(page))
        if source.read(1):
            raise ValueError("extra bytes in the ND snapshot")
    if in_place:
        source_file.rename(native_file)
    write_json(manifest, nz / "manifest.json")


async def run(args):
    from vllm import SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    work = args.work.resolve()
    arm = args.phase
    seed = arm == "seed"
    plan_path = work / "plan.json"
    if seed and not plan_path.is_file():
        write_json(make_plan(args.dataset, args.model), plan_path)
    plan = json.loads(plan_path.read_bytes())
    opts = {"path": str(work / ("nd-store" if seed else "nz-store")), "mode": "seed" if seed else "load"}
    connector, module = "SuperLoadConnector", "superload.integrations.vllm_ascend"
    scheduler = {"async_scheduling": args.async_mla_nz}
    if not seed:
        opts.update(io="direct", stats_path=str(work / f"{arm}-loads.jsonl"), verify_id_prefix=f"{arm}-verify")
        if arm == "paired":
            connector, module = "NZSuperLoadConnector", "superload.integrations.vllm_nz"
            opts.update(policy="superload", stripe_tokens=STRIPE_TOKENS, repair_first_stripe=True,
                        buffer_pages=68, buffer_count=1, byte_staging=True, chunk_pages=16,
                        min_chunk_pages=2, short_chunk_pages=6, short_pages=6, device_scatter_pages=16,
                        device_scatter_library=str(args.scatter.resolve()), device_scatter_async=True)
            if args.async_mla_nz:
                opts["allow_async_mla_nz"] = True
            if args.early_mla_completion:
                scheduler["scheduler_cls"] = "superload.integrations.early_vllm.EarlyCompletionScheduler"
                opts["early_completion"] = f"superload-kv-{uuid4().hex}"
        else:
            policy, chunk, capacity, slots = CONNECTOR_COMPARISON[arm]
            opts.update(policy=policy, chunk_pages=chunk, buffer_pages=capacity, buffer_count=slots)
            if arm == "libra":
                scheduler = libra.scheduler_args(args.libra_tbt_ms)
            elif arm == "strata-io":
                connector, module = "StrataConnector", strata.CONNECTOR_MODULE
                config, scheduler = strata.configuration(args)
                opts.update(config, implementation="strata", strata_cache_pages=32,
                            strata_scatter_library=str(args.scatter.resolve()), mla_decode_layer_wait=True)
                scheduler["worker_cls"] = "macro.nz_strata_worker.StrataNZWorker"
            elif arm == "bidaw":
                opts.update(policy="bidaw", bidaw_cache_pages=32)
        scheduler.setdefault("additional_config", {})["enable_kv_nz"] = True
    transfer = KVTransferConfig(kv_role="kv_both" if seed else "kv_consumer",
                                kv_connector=connector, kv_connector_module_path=module,
                                kv_connector_extra_config=opts)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=args.model, tensor_parallel_size=1, dtype="bfloat16", enforce_eager=True,
        block_size=BLOCK_TOKENS, max_model_len=256, max_num_batched_tokens=256, max_num_seqs=4,
        enable_prefix_caching=False, num_gpu_blocks_override=3,
        kv_cache_memory_bytes=128 << 20, kv_transfer_config=transfer,
        **scheduler,
    ))

    async def request(token_ids, label, count, *, allow_repair=True):
        extras = {"allow_stripe_repair": allow_repair}
        if arm == "bidaw" and len(token_ids) == BLOCK_TOKENS + 1:
            extras["bidaw_session_id"] = "repeated-prefix"
        params = SamplingParams(max_tokens=count, ignore_eos=True, temperature=0,
                                output_kind=RequestOutputKind.DELTA, extra_args=extras)
        return await generate(engine, params, {"token_ids": token_ids, "blocks": int(len(token_ids) > BLOCK_TOKENS)},
                              f"{arm}-{label}", perf_counter_ns(), 0)

    try:
        if seed:
            initial = await request(plan["prompt"], "snapshot", 1)
            write_json({"first_token": initial["first_token_id"]}, work / "seed.json")
        else:
            await request(plan["prompt"], "warm", args.output_tokens)
            methods = ("full", "hybrid") if arm == "paired" else (arm,)
            trials = {method: [] for method in methods}
            cycles = {method: [] for method in methods}
            churn_count = len(plan["churn"])
            for cycle in range(args.rounds + 1):
                for method in (methods if cycle % 2 == 0 else reversed(methods)):
                    start = perf_counter_ns()
                    for i, token in enumerate(plan["churn"]):
                        await request([token], f"churn-{method}-{cycle}-{i}", 1)
                    label = f"measure-{method}-{cycle}" if cycle else f"verify-{method}"
                    row = await request(plan["prompt"], label, args.output_tokens, allow_repair=method == "hybrid")
                    if cycle:
                        trials[method].append([row])
                        cycles[method].append((perf_counter_ns() - start) / 1e6)
                print(f"Finished round {cycle}/{args.rounds}", flush=True)
            result = {"phase": arm, "model": Path(args.model).name, "cycles": cycles, "trials": trials,
                      "churn_requests_per_cycle": churn_count}
            write_json(result, work / f"{arm}-raw.json")
    finally:
        engine.shutdown()
    if seed:
        build_nz_snapshot(work)
        print(json.dumps({"seeded": True}), flush=True)
    else:
        events = read_events(work / f"{arm}-loads.jsonl")
        lookup = strata_event if arm == "strata-io" else load_event
        page_bytes = json.loads((work / "nz-store/manifest.json").read_bytes())["page_bytes"]
        summary, verification = {}, {}
        for method, samples in trials.items():
            expected_bytes = page_bytes * STRIPE_TOKENS // BLOCK_TOKENS if method == "hybrid" else page_bytes
            event = lookup(events, f"{arm}-verify-{method}")
            if not event or event.get("verified_device_bytes", 0) != page_bytes or event["bytes"] != expected_bytes:
                raise ValueError(f"{method}: NZ HBM readback missing")
            verification[method] = event
            for rows in samples:
                row = rows[0]
                event = lookup(events, row["request_id"])
                if not event or event["blocks"] != 1 or event["bytes"] != expected_bytes:
                    raise ValueError(f"{row['request_id']}: unexpected NZ restore size")
                row.update(kv_bytes=page_bytes, storage_bytes=event["storage_bytes"],
                           loaded_bytes=event["bytes"], cached_pages=event["cached_pages"],
                           recovered_pages=event["recovered_pages"], upload_ns=event["upload_ns"],
                           disk_ns=event["disk_ns"])
                if "staging_payload_bytes" in event and event["staging_payload_bytes"] != event["bytes"]:
                    raise ValueError(f"{row['request_id']}: staging charge differs from transferred bytes")
            metrics = summarize(samples, args.output_tokens)
            metrics.update(cycle_median_ms=median(cycles[method]),
                           repairs=sum(rows[0]["loaded_bytes"] < page_bytes for rows in samples),
                           storage_median_bytes=median(rows[0]["storage_bytes"] for rows in samples),
                           transfer_median_bytes=median(rows[0]["loaded_bytes"] for rows in samples),
                           h2d_median_ms=median(rows[0]["upload_ns"] for rows in samples) / 1e6)
            summary[method] = metrics
        if arm == "paired":
            result["exact_output_matches"] = sum(full[0]["output_sha256"] == hybrid[0]["output_sha256"]
                                                 for full, hybrid in zip(trials["full"], trials["hybrid"], strict=True))
        result.update(metrics=summary, verification=verification, reload_config=opts)
        write_json(result, work / f"{arm}.json")
        print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("seed", "paired", *BASELINES))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--scatter", type=Path)
    parser.add_argument("--async-mla-nz", action="store_true", help="test async scheduling for paired stripe reloads")
    parser.add_argument("--early-mla-completion", action="store_true", help="test direct completion notifications")
    parser.add_argument("--model", default="/models/DeepSeek-V2-Lite")
    parser.add_argument("--dataset", type=Path,
                        default=Path("/models/datasets/ShareGPT/ShareGPT_V3_unfiltered_cleaned_split.json"))
    parser.add_argument("--rounds", type=positive, default=12)
    parser.add_argument("--output-tokens", type=positive, default=4)
    libra.add_arguments(parser)
    strata.add_arguments(parser)
    args = parser.parse_args()
    if args.phase in ("paired", "strata-io") and args.scatter is None:
        parser.error("paired and Strata I/O phases need --scatter")
    if args.async_mla_nz and args.phase != "paired":
        parser.error("--async-mla-nz requires the paired stripe comparison")
    if args.early_mla_completion and not args.async_mla_nz:
        parser.error("--early-mla-completion requires --async-mla-nz")
    args.work.mkdir(parents=True, exist_ok=True)
    if (args.work / f"{args.phase}.json").exists():
        raise FileExistsError(args.phase)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
