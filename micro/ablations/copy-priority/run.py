"""Paired Ascend copy-policy ablation using the published SuperLoad loader."""
import argparse
import hashlib
import json
import os
import random
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from superload.benchmark.comparison import verify
from superload.benchmark.prefix import CORPUS_SEED
from superload.dataset.corpus import open_corpus, read_manifest
from superload.dataset.prefix import GEOMETRY
from superload.hardware.device import Ascend, stage_buffer
from superload.schemes.superload import ReloadPipeline, pipeline_config


PAGE = GEOMETRY.page_bytes
GAP_MS = 25
ROUNDS = 4
SEED = 20261130
PLAN_HASH = "56a4bdcfb8fdd411326732efaa9422668ae92bd9a606ab32f4c97ddbe3475b51"
BAILIAN_PLAN_HASH = "e503f0ae73f468579f733bba7b07f2b86743e57c95cb25fca51738d47e79bf55"
PROFILES = (("direct", "direct", "pageable", None),
            ("buffered", "buffered", "pageable", 2),
            ("buffered-pinned", "buffered", "pinned", None))


def prepare_pair(pair, buffered_fd, device, base, zero):
    # In the page-first corpus the offset of a page depends only on its ID.
    if buffered_fd is not None:
        for page in sorted(pair["small"] + pair["large"]):
            if len(os.pread(buffered_fd, PAGE, page * PAGE)) != PAGE:
                raise EOFError(page)
    offset = 0
    for role in ("small", "large"):
        count = len(pair[role])
        for i in {0, count - 1}:
            device.upload(base + (offset + i) * PAGE, zero.address, PAGE)
        offset += count


def measure_profile(stack, device, base, zero, corpus, stored_pages, plan, profile, dst):
    name, mode, host, node = profile
    pairs = plan["pairs"]
    fd = open_corpus(corpus, "page-first", GEOMETRY, mode, page_count=stored_pages)
    stack.callback(os.close, fd)
    config = pipeline_config(mode, host)
    loader = ReloadPipeline(stack, device, fd, stored_pages, config, node)
    warm_fd = fd if mode == "buffered" else None
    def run(pair, priority, expected):
        prepare_pair(pair, warm_fd, device, base, zero)
        loader.prioritize_copy = priority
        result, jobs = loader.run(pair, GAP_MS, base)
        result["checked_pages"] = verify(jobs, device, expected)
        result["chunks"] = loader.chunk_trace
        return result

    expected = {}
    for priority in (False, True):
        run(pairs[0], priority, expected)
    meta = {"config": asdict(config), "memory": loader.memory(), "numa_node": node}
    (dst / f"{name}-config.json").write_text(json.dumps(meta, indent=2))
    rng = random.Random(SEED)
    starting_order = [False, True] * (len(pairs) // 2)
    rng.shuffle(starting_order)
    with (dst / f"{name}.jsonl").open("x", buffering=1) as out:
        for repeat in range(ROUNDS):
            indices = list(range(len(pairs)))
            rng.shuffle(indices)
            for index in indices:
                pair = pairs[index]
                expected = {}
                first = starting_order[index] ^ bool(repeat % 2)
                for position, priority in enumerate((first, not first)):
                    result = run(pair, priority, expected)
                    result.update(profile=name, round=repeat, pair=index, position=position,
                                  copy_priority=priority, timestamp_ms=pair["timestamp_ms"])
                    out.write(json.dumps(result, separators=(",", ":")) + "\n")
            print(f"{name}: finished round {repeat + 1}/{ROUNDS}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--bailian-plan", type=Path)
    args = parser.parse_args()
    plan_path = args.bailian_plan or Path(__file__).with_name("plan.json")
    payload = plan_path.read_bytes()
    plan_hash = BAILIAN_PLAN_HASH if args.bailian_plan else PLAN_HASH
    if hashlib.sha256(payload).hexdigest() != plan_hash:
        raise ValueError("unexpected replay plan for this cohort")
    plan = json.loads(payload)
    pairs = plan["pairs"]
    physical_size = (args.corpus / "page-first.bin").stat().st_size
    stored_pages, remainder = divmod(physical_size, PAGE)
    if remainder or stored_pages < len(plan["file_page_hashes"]):
        raise ValueError("incompatible backing corpus length")
    if read_manifest(args.corpus) != (GEOMETRY, CORPUS_SEED):
        raise ValueError("incompatible corpus content")
    length = max(len(p["small"]) + len(p["large"]) for p in pairs) * PAGE
    args.out.mkdir(exist_ok=False)
    metadata = {"gap_ms": GAP_MS, "rounds": ROUNDS, "seed": SEED, "pairs": len(pairs),
                "device": 0, "corpus": str(args.corpus), "plan_sha256": plan_hash,
                "loader_commit": "0db12071d6bb7cf1813db1c8a8542e1f20feb6a6"}
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2))
    print("Loading Ascend device and starting paired measurements", flush=True)
    with ExitStack() as common:
        device = common.enter_context(Ascend(0))
        base = common.enter_context(device.allocate(length))
        zero = stage_buffer(common, device, PAGE)
        zero.view[:] = bytes(PAGE)
        for profile in PROFILES:
            if args.bailian_plan and profile[0] != "buffered":
                continue
            with ExitStack() as stack:
                measure_profile(stack, device, base, zero, args.corpus, stored_pages, plan, profile, args.out)


if __name__ == "__main__":
    main()
