"""Build disjoint ShareGPT token windows and replay them against a local vLLM."""
import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path


def build(model, dataset, rounds, batch):
    from transformers import AutoTokenizer
    from macro.sharegpt_serving import read_conversations
    from superload.integrations.prefix_store import prefix_key

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    counts = {1: [], 3: []}
    seen = set()
    for record, row in enumerate(read_conversations(dataset)):
        text = "\n".join(item["value"] for item in row["conversations"])
        ids = tokenizer.encode(text, add_special_tokens=False)
        for blocks in (3, 1):
            length = blocks * 2048 + 64
            if len(ids) < length or len(counts[blocks]) >= rounds * batch // 2:
                continue
            key = prefix_key(ids, 2048)
            if key not in seen:
                seen.add(key)
                counts[blocks].append(dict(record=record, blocks=blocks,
                                           prompt=ids[:length], sha256=prefix_key(ids, length)))
            break
        if all(len(v) == rounds * batch // 2 for v in counts.values()):
            break
    if any(len(v) != rounds * batch // 2 for v in counts.values()):
        raise ValueError("insufficient distinct conversations")
    half = batch // 2
    return [sum((counts[b][i:i+half] for b in (3, 1)), [])
            for i in range(0, rounds * half, half)]


def replay_plan(plan, merge_pairs, offsets):
    if merge_pairs:
        if len(plan) < 3 or len(plan) % 2 != 1:
            raise ValueError("expected an even number of timed batches")
        return plan[:1] + [a+b for a, b in zip(plan[1::2], plan[2::2], strict=True)]
    if offsets is not None:
        timed = [job for batch in plan[1:] for job in batch]
        if (not offsets or len(offsets) != len(timed) or offsets != sorted(offsets) or offsets[0] != 0
                or not all(0 <= t < float("inf") for t in offsets)):
            raise ValueError("expected sorted nonnegative offsets from zero for all timed jobs")
        return [plan[0], timed]
    return plan


async def run(args, plan):
    import aiohttp

    async def one(job, salted=False, offset_ms=None):
        prompt = job["prompt"]
        if args.mode == "seed":
            prompt = prompt[:job["blocks"] * 2048]
        n = 1 if args.mode == "seed" else args.tokens
        body = dict(model="q35", prompt=prompt, max_tokens=n, temperature=0,
                    stream=True, ignore_eos=True, return_token_ids=True,
                    stream_options={"include_usage": True})
        if salted:
            # Isolate the reference from both APC and the external prefix store.
            body["cache_salt"] = job["sha256"]
        tokens = []
        if offset_ms is not None:
            await asyncio.sleep(max(0, batch_start + offset_ms / 1000 - time.perf_counter()))
        start = time.perf_counter()
        async with session.post(args.url + "/v1/completions", json=body) as response:
            if response.status != 200:
                raise RuntimeError(await response.text())
            async for raw in response.content:
                if not raw.startswith(b"data: ") or raw.strip() == b"data: [DONE]":
                    continue
                event = json.loads(raw[6:])
                if "error" in event:
                    raise RuntimeError(event)
                for choice in event["choices"]:
                    chunk = choice.get("token_ids") or []
                    if chunk and not tokens:
                        first = time.perf_counter()
                    tokens.extend(chunk)
        end = time.perf_counter()
        if len(tokens) != n:
            raise RuntimeError(f"expected {n} tokens, received {len(tokens)}")
        timing = {} if offset_ms is None else dict(
            planned_ms=offset_ms, submitted_ms=(start - batch_start) * 1000)
        return dict(record=job["record"], sha256=job["sha256"], blocks=job["blocks"], **timing,
                    request_id=event["id"], prompt_tokens=len(prompt),
                    ttft_ms=(first-start)*1000, latency_ms=(end-start)*1000, tokens=tokens)

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        if args.reset_apc:
            async with session.post(args.url + "/reset_prefix_cache") as response:
                response.raise_for_status()
        with args.out.open("x", encoding="utf-8") as output:
            for i, batch in enumerate(plan):
                batch_start = time.perf_counter()
                if args.mode == "seed":
                    results = [await one(job) for job in batch]
                elif args.mode == "verify":
                    results = []
                    for job in batch:
                        reference = await one(job, salted=True)
                        restored = await one(job)
                        results.append(dict(reference=reference, restored=restored))
                        print(job["record"], reference["tokens"] == restored["tokens"], flush=True)
                elif args.arrivals and i:
                    results = await asyncio.gather(*(one(job, args.salted, delay)
                                                     for job, delay in zip(batch, args.offsets, strict=True)))
                else:
                    results = await asyncio.gather(*(one(job, args.salted) for job in batch))
                elapsed = time.perf_counter() - batch_start
                row = dict(round=i, warmup=i == 0, elapsed_s=elapsed, requests=results)
                print(json.dumps(row), file=output, flush=True)
                if args.mode != "verify":
                    print(i, round(elapsed, 3), [round(item["ttft_ms"]) for item in results], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "seed", "run", "verify"])
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--plan", type=Path, default=Path("plan.json"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18355")
    parser.add_argument("--rounds", type=int, default=7, help="including one warmup round")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--reset-apc", action="store_true", help="isolated local dev server only")
    parser.add_argument("--salted", action="store_true", help="force full prefill in run mode")
    shape = parser.add_mutually_exclusive_group()
    shape.add_argument("--merge-pairs", action="store_true")
    shape.add_argument("--arrivals", type=Path, help="JSON array of measured-window submission offsets in ms")
    args = parser.parse_args()
    if args.mode != "run" and (args.salted or args.merge_pairs or args.arrivals):
        parser.error("replay controls require run mode")
    if args.mode == "plan":
        if args.batch < 2 or args.batch % 2 or args.rounds < 2:
            parser.error("need an even positive batch and at least two rounds")
        plan = build(args.model, args.dataset, args.rounds, args.batch)
        with args.plan.open("x") as output:
            json.dump(plan, output)
        print(hashlib.sha256(args.plan.read_bytes()).hexdigest())
    else:
        plan = json.loads(args.plan.read_bytes())
        args.offsets = json.loads(args.arrivals.read_bytes()) if args.arrivals else None
        asyncio.run(run(args, replay_plan(plan, args.merge_pairs, args.offsets)))
