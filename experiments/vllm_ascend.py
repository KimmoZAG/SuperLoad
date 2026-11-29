"""Replay real ShareGPT conversations through the vLLM-Ascend connector."""

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path

from report.vllm_data import SHORT_BLOCKS, load_event, read, read_events, summarize, summarize_report
from superload.cli import positive, write_json
from superload.integrations.prefix_store import prefix_key


LOADS = ((0, 32), (25, 2), (33, 3), (42, 36), (50, 4), (60, 5), (68, 40), (73, 6))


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


def build_plan(dataset, model, block_size):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    selected = {}
    largest_first = sorted(enumerate(LOADS), key=lambda item: item[1][1], reverse=True)
    for row in read_conversations(dataset):
        messages = row.get("conversations", [])
        if not messages:
            continue
        text = "\n".join(f"{message['from']}: {message['value']}" for message in messages)
        for slot, (arrival_ms, blocks) in largest_first:
            length = blocks * block_size + 1
            if slot in selected or len(text) < length:
                continue
            tokens = tokenizer.encode(text, truncation=True, max_length=length)
            if len(tokens) != length or any(tokens == job["token_ids"] for job in selected.values()):
                break
            selected[slot] = {"arrival_ms": arrival_ms, "blocks": blocks, "conversation": row["id"],
                              "prefix_sha256": prefix_key(tokens, length - 1), "token_ids": tokens}
            break
        if len(selected) == len(LOADS):
            break
    if len(selected) != len(LOADS):
        raise ValueError(f"could not find {len(LOADS)} distinct prompts with the required prefix lengths")
    return {"model": model, "dataset": dataset.name, "block_size": block_size,
            "requests": [selected[slot] for slot in range(len(LOADS))]}


async def generate(engine, params, job, request_id, start_ns, arrival_ms):
    target = start_ns + arrival_ms * 1_000_000
    await asyncio.sleep(max(0, target - time.perf_counter_ns()) / 1e9)
    submitted = time.perf_counter_ns()
    first = 0
    tokens = []
    cached = None
    async for output in engine.generate({"prompt_token_ids": job["token_ids"]}, params, request_id):
        produced = output.outputs[0].token_ids
        if produced:
            if not first:
                first = time.perf_counter_ns()
            tokens.extend(produced)
        if output.num_cached_tokens is not None:
            cached = output.num_cached_tokens
    finished = time.perf_counter_ns()
    if not first:
        raise RuntimeError(f"{request_id} produced no tokens")
    return {"request_id": request_id, "blocks": job["blocks"], "cached_tokens": cached,
            "planned_arrival_ms": arrival_ms, "arrival_ms": (submitted - start_ns) / 1e6,
            "ttft_ms": (first - submitted) / 1e6, "finished_ms": (finished - start_ns) / 1e6,
            "output_tokens": len(tokens), "output_sha256": hashlib.sha256(str(tokens).encode("ascii")).hexdigest()}


def compare(work, fifo_labels, superload_labels):
    plan, runs = read(work, {"fifo": fifo_labels, "superload": superload_labels})
    result = summarize_report(plan, runs)
    write_json(result, work / "comparison.json")
    print(json.dumps(result["metrics"], indent=2))


def public_plan(plan):
    requests = [
        {key: value for key, value in request.items() if key != "token_ids"}
        | {"prompt_sha256": prefix_key(request["token_ids"], len(request["token_ids"]))}
        for request in plan["requests"]
    ]
    return {**plan, "model": Path(plan["model"]).name, "requests": requests}


async def run(args, plan):
    import vllm
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM

    work = args.work.resolve()
    mode = "seed" if args.phase == "seed" else "load"
    telemetry = work / f"{args.label}-loads.jsonl"
    if telemetry.exists():
        raise FileExistsError(telemetry)
    reload_config = {
        "chunk_pages": args.chunk_pages, "first_chunk_pages": args.first_chunk_pages,
        "tail_chunk_pages": args.tail_chunk_pages, "buffer_pages": args.buffer_pages,
    }
    transfer = KVTransferConfig(
        kv_connector="SuperLoadConnector", kv_role="kv_both",
        kv_connector_module_path="superload.integrations.vllm_ascend",
        kv_connector_extra_config={"path": str(work / "prefix-store"), "mode": mode, "policy": args.phase,
                                   "io": args.io, "stats_path": str(telemetry), "short_pages": SHORT_BLOCKS,
                                   **reload_config},
    )
    options = AsyncEngineArgs(
        model=args.model, tensor_parallel_size=1, dtype="bfloat16", enforce_eager=True,
        block_size=plan["block_size"], enable_prefix_caching=False, max_model_len=6144,
        max_num_batched_tokens=6144, max_num_seqs=16, kv_cache_memory_bytes=2 << 30,
        kv_transfer_config=transfer,
    )
    params = SamplingParams(max_tokens=args.output_tokens, ignore_eos=True, temperature=0,
                            output_kind=RequestOutputKind.DELTA)
    engine = AsyncLLM.from_engine_args(options)
    seed = []
    trials = []
    try:
        if mode == "seed":
            for i, job in enumerate(plan["requests"]):
                seed.append(await generate(engine, params, job, f"seed-{i}", time.perf_counter_ns(), 0))
        else:
            for trial in range(-1, args.repeat):
                start = time.perf_counter_ns()
                rows = await asyncio.gather(*(
                    generate(engine, params, job, f"{args.label}-{trial}-{i}", start, job["arrival_ms"])
                    for i, job in enumerate(plan["requests"])
                ))
                if trial >= 0:
                    trials.append(rows)
    finally:
        engine.shutdown()

    result = {"phase": args.phase, "label": args.label, "io": args.io, "vllm_version": vllm.__version__,
              "reload_config": reload_config}
    if mode == "seed":
        result["requests"] = seed
    else:
        manifest = json.loads((work / "prefix-store" / "manifest.json").read_bytes())
        events = read_events(telemetry)
        for trial in trials:
            for row in trial:
                event = load_event(events, row["request_id"])
                if event["bytes"] != row["blocks"] * manifest["page_bytes"]:
                    raise RuntimeError(f"{row['request_id']} did not complete the expected storage reload")
                row["kv_ready_ms"] = event["ready_ms"]
                row["kv_bytes"] = event["bytes"]
        result.update(metrics=summarize(trials), trials=trials)
    write_json(result, work / f"{args.label}.json")
    print(json.dumps(result.get("metrics", {"seeded_requests": len(seed)})))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("seed", "fifo", "superload", "compare", "plan"))
    parser.add_argument("--model")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--published-plan", type=Path, help="verify reconstructed prompts against the Release receipt")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--label")
    parser.add_argument("--io", choices=("direct", "buffered"), default="direct")
    parser.add_argument("--repeat", type=positive, default=3)
    parser.add_argument("--output-tokens", type=positive, default=16)
    parser.add_argument("--chunk-pages", type=positive, default=2)
    parser.add_argument("--first-chunk-pages", type=positive)
    parser.add_argument("--tail-chunk-pages", type=positive)
    parser.add_argument("--buffer-pages", type=positive)
    parser.add_argument("--fifo-label", action="append")
    parser.add_argument("--superload-label", action="append")
    args = parser.parse_args()
    if args.phase == "compare":
        compare(args.work, args.fifo_label or ["fifo"], args.superload_label or ["superload"])
        return
    if not args.model:
        parser.error("--model is required for engine runs")
    args.label = args.label or args.phase
    args.work.mkdir(parents=True, exist_ok=True)
    path = args.work / "plan.json"
    if args.phase in ("seed", "plan"):
        if args.dataset is None:
            parser.error("--dataset is required to reconstruct the plan")
        plan = build_plan(args.dataset, args.model, 128)
        if args.published_plan and public_plan(plan) != json.loads(args.published_plan.read_bytes()):
            raise ValueError("reconstructed plan differs from the published request receipt")
        if args.phase == "plan":
            write_json(public_plan(plan), path)
            return
        write_json(plan, path)
    else:
        plan = json.loads(path.read_bytes())
        if plan["model"] != args.model:
            parser.error("model differs from the seeded plan")
    asyncio.run(run(args, plan))


if __name__ == "__main__":
    main()
