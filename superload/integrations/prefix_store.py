"""Immutable page-first snapshots of model-computed attention KV."""

import hashlib
import json
import os
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile


def prefix_key(tokens, length):
    return hashlib.sha256(struct.pack(f"<{length}I", *tokens[:length])).hexdigest()


def page_keys(tokens, block_size, count, start=0):
    """Identify the same KV page across snapshots by its full token prefix."""
    digest = hashlib.sha256()
    keys = []
    for end in range(block_size, (start + count) * block_size + 1, block_size):
        digest.update(struct.pack(f"<{block_size}I", *tokens[end - block_size:end]))
        if end > start * block_size:
            keys.append(digest.digest())
    return tuple(keys)


def nz_prefix_keys(tokens, block_size, prefix_tokens, start, count):
    """Identify each leading NZ slice by the entire causal context through its boundary."""
    digest = hashlib.sha256()
    keys = []
    for block in range(start + count):
        offset = block * block_size
        head = tokens[offset:offset + prefix_tokens]
        tail = tokens[offset + prefix_tokens:offset + block_size]
        digest.update(struct.pack(f"<{prefix_tokens}I", *head))
        if block >= start:
            keys.append(digest.digest())
        digest.update(struct.pack(f"<{block_size - prefix_tokens}I", *tail))
    return tuple(keys)


@dataclass(frozen=True)
class PrefixExtent:
    first_page: int
    blocks: int


class PrefixStore:
    def __init__(self, root, *, model, block_size, create=False, indexed=False):
        root = Path(root)
        self.file = root / "kv.bin"
        self.manifest = root / "manifest.json"
        self._native_alias_path = root / "native-page-aliases.json"
        self.model = model
        self.block_size = block_size
        self.indexed = indexed
        self.page_bytes = 0
        self.layout = []
        self.entries = {}
        self.page_index = {}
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
            self.page_index = {bytes.fromhex(key): page for key, page in data.get("page_index", {}).items()}
            if any(len(key) != 32 or not isinstance(page, int) or not 0 <= page < self.pages
                   for key, page in self.page_index.items()):
                raise ValueError("invalid prefix store page index")
        elif not create:
            raise FileNotFoundError(f"seed the prefix store first: {self.manifest}")
        else:
            root.mkdir(parents=True, exist_ok=True)
            self.file.touch(exist_ok=False)
        self.lengths = sorted({extent.blocks * block_size for extent in self.entries.values()}, reverse=True)

    def read_native_aliases(self):
        metadata = json.loads(self._native_alias_path.read_bytes())
        if metadata["manifest_sha256"] != hashlib.sha256(self.manifest.read_bytes()).hexdigest():
            raise ValueError("native aliases were built for a different KV snapshot")
        aliases = {int(page): target for page, target in metadata["aliases"].items()}
        if any(not isinstance(target, int) or not 0 <= target < page < self.pages or target in aliases
               for page, target in aliases.items()):
            raise ValueError("invalid native alias page locations")
        return aliases

    def write_native_aliases(self, aliases):
        data = {"manifest_sha256": hashlib.sha256(self.manifest.read_bytes()).hexdigest(), "aliases": aliases}
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self._native_alias_path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(json.dumps(data) + "\n")
                stream.close()
                temporary.replace(self._native_alias_path)
            finally:
                temporary.unlink(missing_ok=True)

    def match(self, tokens, computed=0):
        if self.indexed:
            block_count = (len(tokens) - 1) // self.block_size
            cached_blocks = computed // self.block_size
            if block_count <= cached_blocks:
                return None
            keys = page_keys(tokens, self.block_size, block_count - cached_blocks, start=cached_blocks)
            for blocks, key in zip(range(block_count, cached_blocks, -1), reversed(keys), strict=True):
                end = self.page_index.get(key)
                if end is not None:
                    if end + 1 < blocks:
                        raise ValueError("prefix index points before the snapshot")
                    return PrefixExtent(end + 1 - blocks, blocks)
            return None
        for length in self.lengths:
            if computed < length < len(tokens):
                extent = self.entries.get(prefix_key(tokens, length))
                if extent is not None:
                    return extent
        return None

    def append(self, key, blocks, raw_pages, *, keys=()):
        if key in self.entries:
            return
        if keys and (len(keys) != blocks or any(len(key) != 32 for key in keys)):
            raise ValueError("invalid prefix store page keys")
        extent = PrefixExtent(self.pages, blocks)
        index = self.page_index.copy()
        for offset, digest in enumerate(keys):
            index.setdefault(digest, extent.first_page + offset)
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
                if index:
                    metadata["page_index"] = {digest.hex(): page for digest, page in index.items()}
                temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
                temporary.replace(self.manifest)
            except BaseException:
                out.truncate(previous_bytes)
                temporary.unlink(missing_ok=True)
                raise
        self.entries[key] = extent
        self.page_index = index
        self.pages += blocks
        self.lengths = sorted(set(self.lengths) | {blocks * self.block_size}, reverse=True)
