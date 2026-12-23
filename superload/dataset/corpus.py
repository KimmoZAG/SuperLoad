"""KV corpus layouts and an independent byte-level verification oracle."""

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock

from .geometry import Geometry


LAYOUTS = ("layer-major", "page-first")
_seek_lock = Lock()


@dataclass(frozen=True)
class Extent:
    offset: int
    target: int
    size: int


def page_bytes(seed, page, size):
    key = f"superload-v1/kv/{seed}/{page}".encode()
    return hashlib.shake_256(key).digest(size)


def page_extents(layout, spec, page, target, page_count):
    plane = spec.plane_bytes
    if layout == "page-first":
        return [Extent(page * spec.page_bytes, target, spec.page_bytes)]
    if layout == "layer-major":
        return [
            Extent((i * page_count + page) * plane, target + i * plane, plane)
            for i in range(spec.layers * 2)
        ]
    raise ValueError(f"unknown layout: {layout}")


def make_plan(layout, spec, pages, page_count):
    spans = []
    for i, page in enumerate(pages):
        for current in page_extents(layout, spec, page, i * spec.page_bytes, page_count):
            if spans:
                prev = spans[-1]
                if prev.offset + prev.size == current.offset and prev.target + prev.size == current.target:
                    spans[-1] = Extent(prev.offset, prev.target, prev.size + current.size)
                    continue
            spans.append(current)
    return tuple(spans)


def write_at(fd, data, offset):
    view = memoryview(data)
    while view:
        if hasattr(os, "pwrite"):
            count = os.pwrite(fd, view, offset)
        else:
            with _seek_lock:
                os.lseek(fd, offset, os.SEEK_SET)
                count = os.write(fd, view)
        if count <= 0:
            raise OSError("pwrite made no progress")
        offset += count
        view = view[count:]


def generate(directory, spec, seed, *, page_count, layouts=LAYOUTS, pages=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.json"
    if manifest.exists() or any((directory / f"{name}.bin").exists() for name in layouts):
        raise FileExistsError(f"choose an empty corpus directory: {directory}")
    materialized = None if pages is None else sorted(set(pages))
    if materialized is not None and (not materialized or min(materialized) < 0 or max(materialized) >= page_count):
        raise ValueError("materialized pages must belong to the corpus")
    files = {}
    try:
        for name in layouts:
            files[name] = (directory / f"{name}.bin").open("xb")
            if materialized is not None:
                files[name].truncate(page_count * spec.page_bytes)
        for page in range(page_count) if materialized is None else materialized:
            canonical = page_bytes(seed, page, spec.page_bytes)
            for name, handle in files.items():
                for extent in page_extents(name, spec, page, 0, page_count):
                    write_at(handle.fileno(), canonical[extent.target:extent.target + extent.size], extent.offset)
        for handle in files.values():
            os.fsync(handle.fileno())
    except BaseException:
        for name, handle in files.items():
            handle.close()
            (directory / f"{name}.bin").unlink()
        raise
    else:
        for handle in files.values():
            handle.close()
    metadata = {"schema": 1, "seed": seed, "geometry": asdict(spec)}
    if materialized is not None:
        metadata["materialized_pages"] = materialized
    manifest.write_text(json.dumps(metadata) + "\n", encoding="utf-8")


def read_manifest(directory):
    manifest = json.loads((Path(directory) / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != 1:
        raise ValueError("unsupported corpus format")
    return Geometry(**manifest["geometry"]), int(manifest["seed"])


def open_corpus(directory, layout, spec, mode, *, page_count):
    path = Path(directory) / f"{layout}.bin"
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    if mode == "direct":
        if not hasattr(os, "O_DIRECT") or spec.plane_bytes % os.sysconf("SC_PAGESIZE"):
            raise ValueError("direct I/O requires Linux and page-aligned KV planes")
        flags |= os.O_DIRECT
    fd = os.open(path, flags)
    if os.fstat(fd).st_size != page_count * spec.page_bytes:
        os.close(fd)
        raise ValueError(f"invalid corpus size: {path.name}")
    return fd


def _read_at(fd, target, offset):
    if hasattr(os, "preadv"):
        return os.preadv(fd, [target], offset)
    # Seek and read are a single operation for buffered platforms without preadv.
    with _seek_lock:
        os.lseek(fd, offset, os.SEEK_SET)
        data = os.read(fd, len(target))
    target[:len(data)] = data
    return len(data)


def read_spans(fd, storage, spans):
    calls = byte_count = 0
    for extent in spans:
        pos = 0
        while pos < extent.size:
            target = extent.target + pos
            count = _read_at(fd, storage[target:extent.target + extent.size], extent.offset + pos)
            if not count:
                raise EOFError(f"short corpus read at offset {extent.offset + pos}")
            calls += 1
            byte_count += count
            pos += count
    return calls, byte_count
