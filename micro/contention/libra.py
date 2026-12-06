"""Run a controlled prefill/decode mixed batch on one Ascend NPU."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from macro.libra import positive_ms, scheduler_args
from superload.cli import write_json
from superload.hardware.preflight import require_idle
from superload.schemes.libra import DEFAULT_TBT_MS


def run(model, target_ms, stats):
    # Manual engine steps let us submit the prefill at a known decode boundary.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm.engine.arg_utils import EngineArgs
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine.llm_engine import LLMEngine

    require_idle(stats.parent)
    engine = LLMEngine.from_engine_args(EngineArgs(
        model=model, dtype="bfloat16", tensor_parallel_size=1, enforce_eager=True,
        max_model_len=1024, max_num_batched_tokens=1024, max_num_seqs=2,
        enable_prefix_caching=False, kv_cache_memory_bytes=1 << 30,
        **scheduler_args(target_ms, stats),
    ))
    decode = SamplingParams(max_tokens=16, ignore_eos=True, temperature=0, output_kind=RequestOutputKind.DELTA)
    prefill = SamplingParams(max_tokens=1, temperature=0, output_kind=RequestOutputKind.DELTA)
    outputs = {}
    try:
        engine.add_request("decode", {"prompt_token_ids": list(range(128, 256))}, decode)
        prefill_submitted = False
        while engine.has_unfinished_requests():
            for output in engine.step():
                count = len(output.outputs[0].token_ids)
                outputs[output.request_id] = outputs.get(output.request_id, 0) + count
            if not prefill_submitted and outputs.get("decode", 0):
                engine.add_request("prefill", {"prompt_token_ids": list(range(256, 768))}, prefill)
                prefill_submitted = True
    finally:
        engine.engine_core.shutdown()

    if outputs != {"decode": 16, "prefill": 1}:
        raise RuntimeError(f"unexpected token counts: {outputs}")
    batches = [json.loads(line) for line in stats.read_text(encoding="utf-8").splitlines()]
    mixed = [row for row in batches if row["decode_requests"] and row["prefill_tokens"]]
    if not mixed or any(row["prefill_tokens"] > row["prefill_budget_tokens"] for row in mixed):
        raise RuntimeError("the scheduler did not execute a budgeted mixed batch")
    return {"target_tbt_ms": target_ms, "batches": batches, "mixed_batches": len(mixed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/models/Qwen2.5-3B-Instruct")
    parser.add_argument("--libra-tbt-ms", type=positive_ms, default=DEFAULT_TBT_MS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="superload-libra-") as directory:
        result = run(args.model, args.libra_tbt_ms, Path(directory) / "batches.jsonl")
    write_json(result, args.output)
    print(f"Verified {result['mixed_batches']} mixed batches", flush=True)


if __name__ == "__main__":
    main()
