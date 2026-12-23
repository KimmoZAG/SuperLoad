"""Controlled read-dispatch ablation on five published SuperLoad replay plans."""
import hashlib
import json
import os
import random
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import sys

from superload.benchmark.comparison import verify
from superload.benchmark.prefix import CORPUS_SEED
from superload.dataset.corpus import open_corpus, read_manifest
from superload.dataset.prefix import GEOMETRY
from superload.hardware.device import Ascend, stage_buffer
from superload.schemes.superload import PipelineConfig, ReloadPipeline

PAGE = GEOMETRY.page_bytes
SEED = 20261201
NROUNDS = 4
NAMES = ("mooncake-agent", "qwen-to-c", "mooncake-conversation", "qwen-to-b", "freeinference")


def prepare(pair, buffered_fd, device, base, zero):
    if buffered_fd is not None:
        for page in sorted(pair["small"] + pair["large"]):
            if len(os.pread(buffered_fd, PAGE, page * PAGE)) != PAGE:
                raise EOFError(page)
    offset = 0
    for role in ("small", "large"):
        n = len(pair[role])
        for i in {0, n - 1}:
            device.upload(base + (offset + i) * PAGE, zero.address, PAGE)
        offset += n


def trial(loader, idx, pair, arm, gap, small_first, fd, device, base, zero, expected):
    prepare(pair, fd, device, base, zero)
    loader.read_policy = arm
    loader.small_first = small_first
    row, jobs = loader.run(pair, gap, base)
    row["verified_pages"] = verify(jobs, device, expected)
    row["read_dispatches"] = loader.dispatches
    row.update(pair=idx, gap=gap, arm=arm, small_first=small_first, timestamp_ms=pair["timestamp_ms"])
    return row


def measure(name, pairs, io, corpus, physical_pages, device, base, zero, out):
    with ExitStack() as stack:
        fd = open_corpus(corpus, "page-first", GEOMETRY, io, page_count=physical_pages)
        stack.callback(os.close, fd)
        node = 2 if io == "buffered" else None
        cfg = PipelineConfig(head=2, body=2, depth=2, readers=1, huge_pages=node is not None)
        loader = ReloadPipeline(stack, device, fd, physical_pages, cfg, node)
        buffered = fd if io == "buffered" else None
        metadata = {"config": asdict(cfg), "pool": loader.memory(), "pairs": len(pairs),
                    "chunk_bytes": 2 * PAGE, "copy_policy": "fifo", "numa_node": node}
        (out / f"{name}-{io}-config.json").write_text(json.dumps(metadata, indent=2))
        for arm in ("rr", "size"):
            trial(loader, 0, pairs[0], arm, 25, False, buffered, device, base, zero, {})
        rng = random.Random(SEED)
        # Each pair sees all four combinations of initial RR order and arm order.
        patterns = [i % 4 for i in range(len(pairs))]
        rng.shuffle(patterns)
        with (out / f"{name}-{io}.jsonl").open("x", buffering=1) as log:
            for repeat in range(NROUNDS):
                indices = list(range(len(pairs)))
                rng.shuffle(indices)
                for idx in indices:
                    pair = pairs[idx]
                    gaps = [0, 25]
                    rng.shuffle(gaps)
                    expected = {}
                    for gap in gaps:
                        pattern = repeat ^ patterns[idx]
                        small_first = bool(pattern & 2)
                        order = ("size", "rr") if pattern & 1 else ("rr", "size")
                        for pos, arm in enumerate(order):
                            row = trial(loader, idx, pair, arm, gap, small_first, buffered, device, base, zero, expected)
                            row.update(profile=io, cohort=name, round=repeat, position=pos)
                            log.write(json.dumps(row, separators=(",", ":")) + "\n")
                print(f"{name} {io}: round {repeat+1}/{NROUNDS} finished", flush=True)


def main():
    corpus, out = map(Path, sys.argv[1:3])
    names = sys.argv[3:] or NAMES
    if len(set(names)) != len(names) or set(names) - set(NAMES):
        raise ValueError("choose distinct published cohort names")
    if read_manifest(corpus) != (GEOMETRY, CORPUS_SEED):
        raise ValueError("corpus does not match published geometry and seed")
    physical_pages, rem = divmod((corpus / "page-first.bin").stat().st_size, PAGE)
    plans = {}
    hashes = {}
    for name in names:
        payload = (Path(__file__).with_name("plans") / f"{name}.json").read_bytes()
        plan = json.loads(payload)
        if rem or len(plan["file_page_hashes"]) > physical_pages:
            raise ValueError(f"{name}: incompatible corpus size")
        hashes[name] = hashlib.sha256(payload).hexdigest()
        plans[name] = plan["pairs"]
    maximum = max(len(p["small"]) + len(p["large"]) for pairs in plans.values() for p in pairs)
    out.mkdir(exist_ok=False)
    (out / "run.json").write_text(json.dumps({"seed": SEED, "rounds": NROUNDS, "plan_hashes": hashes,
        "commit": "0db12071d6bb7cf1813db1c8a8542e1f20feb6a6", "corpus": str(corpus)}, indent=2))
    with ExitStack() as stack:
        device = stack.enter_context(Ascend(0))
        base = stack.enter_context(device.allocate(PAGE * maximum))
        zero = stage_buffer(stack, device, PAGE)
        zero.view[:] = bytes(PAGE)
        for name in names:
            for io in ("buffered", "direct"):
                measure(name, plans[name], io, corpus, physical_pages, device, base, zero, out)

if __name__ == "__main__":
    main()
