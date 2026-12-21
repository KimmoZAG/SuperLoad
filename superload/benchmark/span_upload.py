"""Count transfer calls and check the final bytes of two synthetic TP2 layouts on CPU."""

import ctypes
import hashlib
import json
import tempfile
from pathlib import Path

from superload import CPU, Geometry, ReloadScheduler
from superload.integrations.hybrid import PAGE, split_pages


class CountCopies(CPU):
    def __init__(self):
        self.copies = 0
        self.bytes = 0

    def upload(self, dest, source, size):
        self.copies += 1
        self.bytes += size
        super().upload(dest, source, size)


def layout(blocks):
    # An illustrative order: ten attention layers with separate K and V
    # allocations, then thirty convolution/state pairs and private padding.
    spans = [PAGE] * (20 * blocks) + [24576, PAGE] * 30
    return spans + [(-sum(spans)) % PAGE]


def trial(path, blocks, chunk):
    sizes = layout(blocks)
    page_count = sum(sizes) // PAGE
    data = bytearray(sum(sizes) + len(sizes))
    start = ctypes.addressof(ctypes.c_char.from_buffer(data))
    offset = 0
    spans = []
    for size in sizes:
        spans.append((start + offset, size))
        offset += size + 1
    geometry = Geometry(layers=1, heads=1, head_dim=1, tokens=PAGE // 2, dtype_bytes=1)
    pages = list(range(page_count))
    reference = hashlib.sha256()
    with path.open("rb") as file:
        for _ in pages:
            reference.update(file.read(PAGE))

    def run(method):
        ctypes.memset(start, 0, len(data))
        cpu = CountCopies()
        with ReloadScheduler(path, geometry=geometry, device=cpu, chunk_pages=chunk,
                             first_chunk_pages=2, short_pages=51, buffer_pages=28) as queue:
            if method == "span":
                future = queue.submit_spans(pages, spans)
            else:
                future = queue.submit_scattered(pages, split_pages(spans))
            result = future.result(timeout=60)
        actual = hashlib.sha256()
        for address, size in spans:
            actual.update(ctypes.string_at(address, size))
            if data[address - start + size]:
                raise ValueError("overwrote guard byte")
        if actual.digest() != reference.digest() or not (
            result.storage_bytes == result.bytes_copied == cpu.bytes == sum(sizes)
        ):
            raise ValueError("byte mismatch")
        return cpu.copies

    return dict(prefix_tokens=blocks * 2048, pages=page_count, chunk=chunk,
                page_calls=run("page"), span_calls=run("span"), sha256=reference.hexdigest())


def main():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pages.bin"
        with path.open("wb") as file:
            for i in range(91):
                file.write(bytes([i + 1]) * PAGE)
        results = [trial(path, blocks, chunk) for blocks in (1, 3) for chunk in (8, 28)]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
