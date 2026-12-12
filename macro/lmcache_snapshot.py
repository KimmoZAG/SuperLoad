"""Prepare the published KV residency in LMCache before serving starts."""

from contextlib import AsyncExitStack, asynccontextmanager
import json
import os
from pathlib import Path
from zipfile import ZipFile

from superload.integrations.prefix_store import page_keys, prefix_key


def verify_seed_plan(plan, archive_path):
    """Check physical page positions against the published SuperLoad snapshot."""
    with ZipFile(archive_path) as archive:
        reference = json.loads(archive.read("manifest.json"))
    count = 0
    extents, index = {}, {}
    for seed in plan["seed_prompts"]:
        tokens, blocks = seed["token_ids"], seed["blocks"]
        block_size = plan["block_size"]
        extents[prefix_key(tokens, blocks * block_size)] = {"first_page": count, "blocks": blocks}
        for offset, key in enumerate(page_keys(tokens, block_size, blocks)):
            index.setdefault(key.hex(), count + offset)
        count += blocks
    if extents != reference["prefixes"] or index != reference["page_index"]:
        raise ValueError("LMCache seed positions differ from the published snapshot")


def seed_object_keys(seeds, model):
    from lmcache.v1.common.token_hasher import TokenHasher
    from lmcache.v1.distributed.api import ObjectKey

    size = 128
    hasher = TokenHasher(chunk_size=size, hash_algorithm="blake3")
    physical_keys = []
    for seed in seeds:
        tokens, count = seed["token_ids"], seed["blocks"]
        physical_keys.extend(
            ObjectKey(chunk_hash=digest, model_name=model,
                      kv_rank=ObjectKey.ComputeKVRank(1, 0, 1, 0), object_group_id=0,
                      tags={"kv_dtype": "bf16"})
            for digest in hasher.compute_chunk_hashes(tokens, end=count * size)
        )
    return physical_keys


def load_hot_pages(engine, config):
    import torch
    from lmcache.v1.common.api import MemoryLayoutDesc
    from lmcache.v1.distributed.error import L1Error
    from lmcache.v1.distributed.key_codec import encode_fs_filename

    plan = json.loads(Path(config["plan"]).read_text(encoding="utf-8"))
    physical_keys = seed_object_keys(plan["seed_prompts"], config["model"])
    hot = {page: physical_keys[page] for page in config["hot_pages"]}
    disk = Path(config["ssd"])
    page_bytes = config["page_bytes"]
    expected = {encode_fs_filename(key) for key in physical_keys}
    present = {path.name for path in disk.glob("*.data") if path.stat().st_size == page_bytes}
    if present != expected:
        raise RuntimeError(f"LMCache seed snapshot differs: {len(expected - present)} missing, "
                           f"{len(present - expected)} unexpected")
    if len(hot) != 32:
        raise RuntimeError("Expected 32 hot page positions in the reference")
    # Several physical snapshot positions share the same prefix and native cache key.
    hot_keys = list(dict.fromkeys(hot.values()))
    managers = {m.config.tag: m for m in engine.storage_manager.l1_managers()}
    staging, resident = managers["staging"], managers["resident"]
    # The Ascend MP transfer consumes the object's flat byte tensor.
    layout = MemoryLayoutDesc([torch.Size([page_bytes])], [torch.uint8])
    tag = "snapshot-initialization"
    # Exercise Direct I/O on the actual staging backing before accepting the run.
    cold = next(key for key in physical_keys if key not in hot_keys)
    error, buffer = staging.reserve_write(
        keys=[cold], is_temporary=[True], layout_desc=layout, tag=tag
    )[cold]
    if error != L1Error.SUCCESS or buffer is None:
        raise RuntimeError(f"Could not allocate staging KV page: {error}")
    try:
        fd = os.open(disk / encode_fs_filename(cold), os.O_RDONLY | os.O_DIRECT)
        try:
            if os.readv(fd, [buffer.byte_array]) != page_bytes:
                raise RuntimeError("Incomplete Direct I/O read into LMCache staging")
        finally:
            os.close(fd)
    finally:
        staging.finish_write_and_delete([cold], tag)
    allocations = resident.reserve_write(
        keys=hot_keys, is_temporary=[False] * len(hot_keys), layout_desc=layout, tag=tag
    )
    for key, (error, memory) in allocations.items():
        if error != L1Error.SUCCESS or memory is None:
            raise RuntimeError(f"Could not allocate resident KV page: {error}")
        with (disk / encode_fs_filename(key)).open("rb") as source:
            if source.readinto(memory.byte_array) != page_bytes:
                raise RuntimeError("Incomplete read of a resident KV page")
    if any(error != L1Error.SUCCESS for error in resident.finish_write(hot_keys, tag).values()):
        raise RuntimeError("Could not publish the resident KV pages")

    resident_used, resident_total = resident.get_memory_usage()
    staging_used, staging_total = staging.get_memory_usage()
    if (resident_used, resident_total, staging_used, staging_total) != (
        len(hot_keys) * page_bytes, 32 * page_bytes, 0, 84 * page_bytes
    ):
        raise RuntimeError(f"Unexpected L1 allocation: {resident_used}/{resident_total} resident, "
                           f"{staging_used}/{staging_total} staging")
    Path(config["report"]).write_text(json.dumps({
        "snapshot_pages": len(expected),
        "hot_pages": {page: encode_fs_filename(key) for page, key in hot.items()},
        "resident_bytes": resident_total,
        "staging_bytes": staging_total,
        "direct_io_preflight_bytes": page_bytes,
    }, indent=2) + "\n", encoding="utf-8")


def main():
    import argparse
    import torch

    from lmcache.cli.commands.server import ServerCommand
    from lmcache.v1.multiprocess.http_server import app
    from lmcache.v1.server_common.memory.allocators.lazy_memory_allocator import LazyMemoryAllocator

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-config", type=Path, required=True)
    command = ServerCommand()
    command.add_arguments(parser)
    args = parser.parse_args()
    config = json.loads(args.snapshot_config.read_text(encoding="utf-8"))
    native_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def initialize_snapshot(application):
        async with AsyncExitStack() as lifetime:
            chunk_size = LazyMemoryAllocator.PIN_CHUNK_SIZE
            try:
                # Commit both ordinary host-memory pools in full without adding
                # the default 64 MiB arena rounding to their usable budgets.
                LazyMemoryAllocator.PIN_CHUNK_SIZE = 4096
                await lifetime.enter_async_context(native_lifespan(application))
            finally:
                LazyMemoryAllocator.PIN_CHUNK_SIZE = chunk_size
            load_hot_pages(application.state.engine, config)
            yield

    app.router.lifespan_context = initialize_snapshot
    torch.npu.set_device(0)
    command.execute(args)


if __name__ == "__main__":
    main()
