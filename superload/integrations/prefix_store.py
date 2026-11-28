"""Immutable page-first snapshots of model-computed attention KV."""

import hashlib
import json
import os
import struct
from dataclasses import asdict, dataclass
from pathlib import Path


def prefix_key(tokens, length):
    return hashlib.sha256(struct.pack(f"<{length}I", *tokens[:length])).hexdigest()


@dataclass(frozen=True)
class PrefixExtent:
    first_page: int
    blocks: int


class PrefixStore:
    def __init__(self, root, *, model, block_size, create=False):
        root = Path(root)
        self.file = root / "kv.bin"
        self.manifest = root / "manifest.json"
        self.model = model
        self.block_size = block_size
        self.page_bytes = 0
        self.layout = []
        self.entries = {}
        self.pages = 0
        if self.manifest.is_file():
            data = json.loads(self.manifest.read_bytes())
            if (data["schema"], data["model"], data["block_size"]) != (1, model, block_size):
                raise ValueError("prefix store does not match this model and block size")
            self.page_bytes = data["page_bytes"]
            self.layout = data["layout"]
            self.entries = {key: PrefixExtent(**value) for key, value in data["prefixes"].items()}
            for extent in sorted(self.entries.values(), key=lambda entry: entry.first_page):
                if extent.first_page != self.pages or extent.blocks <= 0:
                    raise ValueError("invalid prefix store extents")
                self.pages += extent.blocks
            if self.page_bytes <= 0 or self.file.stat().st_size != self.pages * self.page_bytes:
                raise ValueError("invalid prefix store size")
        elif not create:
            raise FileNotFoundError(f"seed the prefix store first: {self.manifest}")
        else:
            root.mkdir(parents=True, exist_ok=True)
            self.file.touch(exist_ok=False)
        self.lengths = sorted({extent.blocks * block_size for extent in self.entries.values()}, reverse=True)

    def match(self, tokens, computed=0):
        for length in self.lengths:
            if computed < length < len(tokens):
                extent = self.entries.get(prefix_key(tokens, length))
                if extent is not None:
                    return extent
        return None

    def append(self, key, blocks, raw_pages):
        if key in self.entries:
            return
        extent = PrefixExtent(self.pages, blocks)
        previous_bytes = self.pages * self.page_bytes
        temporary = self.manifest.with_suffix(".tmp")
        with self.file.open("r+b") as out:
            try:
                out.seek(previous_bytes)
                for part in raw_pages:
                    out.write(part)
                if out.tell() - previous_bytes != blocks * self.page_bytes:
                    raise ValueError("wrong number of stored KV bytes")
                out.flush()
                os.fsync(out.fileno())
                metadata = {
                    "schema": 1, "model": self.model, "block_size": self.block_size,
                    "page_bytes": self.page_bytes, "layout": self.layout,
                    "prefixes": {entry: asdict(value) for entry, value in (self.entries | {key: extent}).items()},
                }
                temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
                temporary.replace(self.manifest)
            except BaseException:
                out.truncate(previous_bytes)
                temporary.unlink(missing_ok=True)
                raise
        self.entries[key] = extent
        self.pages += blocks
