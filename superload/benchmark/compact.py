"""Plan FIFO eviction or copy retained TP2 snapshots to a fresh offline store."""

import argparse
import hashlib
import json
import os
import tempfile
from contextlib import ExitStack, closing
from dataclasses import asdict, replace
from pathlib import Path

from ..integrations.dynamic import (
    DynamicConfig,
    DynamicIndex,
    DynamicShard,
    atomic_json,
    payload_bytes,
)
from ..integrations.hybrid import PAGE


def retain(entries, keep_mib):
    """Evict oldest entries until the intact suffix fits the per-rank limit."""
    if type(keep_mib) is not int or keep_mib < 0:
        raise ValueError("keep_mib must be a nonnegative integer")
    remaining = keep_mib
    retained = []
    for entry in reversed(entries):
        if entry.blocks > remaining:
            break
        remaining -= entry.blocks
        retained.append(entry)
    return list(reversed(retained))


def _chunks(file, entry):
    left = payload_bytes(entry.tokens)
    with file.open("rb") as src:
        src.seek(entry.first_page * PAGE)
        while left:
            piece = src.read(min(left, PAGE))
            if not piece:
                raise ValueError("short snapshot read")
            left -= len(piece)
            yield piece


def _copy(source, target, old, new):
    digest = hashlib.sha256()

    def stream():
        for piece in _chunks(source.file, old):
            digest.update(piece)
            yield piece

    target.write(new, stream())
    readback = hashlib.sha256()
    for piece in _chunks(target.file, new):
        readback.update(piece)
    if readback.digest() != digest.digest():
        raise ValueError("snapshot readback mismatch")


def _publish(folder, dest, config, shards, layouts, retained):
    target_cfg = DynamicConfig(
        dict(path=folder, snapshot_stride=config.stride, dynamic_store_mib=config.capacity),
        config.header["identity"],
    )
    with ExitStack() as stack:
        targets = [
            stack.enter_context(closing(DynamicShard(target_cfg, rank, layout)))
            for rank, layout in enumerate(layouts)
        ]
        new_entries = []
        page = 0
        for old in retained:
            new = replace(old, first_page=page)
            for left, right in zip(shards, targets, strict=True):
                _copy(left, right, old, new)
            new_entries.append(asdict(new))
            page += new.blocks
        atomic_json(target_cfg.manifest, dict(header=target_cfg.header, entries=new_entries))

    # Publish the manifest last. mkdir refuses existing files, directories and symlinks.
    # Hard links are within one filesystem and never replace an existing name.
    dest.mkdir()
    for shard in targets:
        for file in (shard.file, shard.file.with_suffix(".json")):
            os.link(file, dest / file.name)
    os.link(target_cfg.manifest, dest / target_cfg.manifest.name)


def compact(source, keep_mib, destination=None):
    """Hold all three production locks throughout planning, copying and verification."""
    root = Path(source).resolve(strict=True)
    if destination is not None:
        dest = Path(destination).absolute()
        if os.path.lexists(dest) or dest.resolve().is_relative_to(root):
            raise ValueError("destination must be new and outside the source store")
    header = json.loads((root / "dynamic-index.json").read_bytes())["header"]
    config = DynamicConfig(
        dict(
            path=root,
            dynamic_store_mib=header["capacity"],
            snapshot_stride=header["stride"],
            write_back=False,
        ),
        header["identity"],
    )
    if keep_mib > config.capacity:
        raise ValueError("keep_mib exceeds store capacity")
    with ExitStack() as locks:
        index = locks.enter_context(closing(DynamicIndex(config)))
        if index.pages > config.capacity:
            raise ValueError("source index exceeds capacity")
        layouts, shards = [], []
        for rank in (0, 1):
            layout = json.loads((root / f"dynamic-rank{rank}.json").read_bytes())["layout"]
            layouts.append(layout)
            shards.append(locks.enter_context(closing(DynamicShard(config, rank, layout))))
        if layouts[0] != layouts[1]:
            raise ValueError("different TP2 layouts")
        entries = list(index.entries.values())
        retained = retain(entries, keep_mib)
        used = sum(e.blocks for e in retained)
        if destination is not None:
            with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".superload-") as temp:
                _publish(Path(temp) / "store", dest, config, shards, layouts, retained)
        return dict(
            dry_run=destination is None,
            evicted=len(entries) - len(retained),
            retained=len(retained),
            before_mib_per_rank=index.pages,
            after_mib_per_rank=used,
            free_mib_per_rank=config.capacity - used,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--keep-mib", type=int, required=True)
    parser.add_argument("--output", type=Path, help="new directory, omit for a dry run")
    args = parser.parse_args()
    print(json.dumps(compact(args.source, args.keep_mib, args.output), indent=2))


if __name__ == "__main__":
    main()
