"""Materialize native NZ whole pages and aligned suffixes from an MLA snapshot."""

import hashlib
import json
from contextlib import ExitStack

from superload.cli import write_json
from superload.integrations.nz_stripes import NATIVE_LAYOUT, NZPage


BLOCK_TOKENS = 128
PREFIX_TOKENS = 64


def build_nz_snapshot(work, *, nd_name="nd-store", nz_name="nz-store", in_place=False):
    import numpy as np

    nd = work / nd_name
    manifest = json.loads((nd / "manifest.json").read_bytes())
    layout = manifest["layout"]
    page_layout = NZPage(BLOCK_TOKENS, PREFIX_TOKENS, tuple(plane[3] for plane in layout))
    nz = work / nz_name
    nz.mkdir()
    for entry in layout:
        _, shape, dtype, width = entry
        if dtype != "torch.bfloat16" or shape[:2] != [BLOCK_TOKENS, 1] or width != 2 * BLOCK_TOKENS * shape[-1]:
            raise ValueError("the snapshot is not standard BF16 MLA ND")
        entry.append(NATIVE_LAYOUT)
    source_file = nd / "kv.bin"
    native_file = nz / "kv.bin"
    if in_place:
        # Move the generated ND file out of its manifest before changing its layout.
        source_file = source_file.rename(nz / "kv.converting")
    prefix_digests = []
    with ExitStack() as stack:
        source = stack.enter_context(source_file.open("r+b" if in_place else "rb"))
        native = source if in_place else stack.enter_context(native_file.open("wb"))
        sidecar = stack.enter_context((nz / "suffixes.bin").open("wb"))
        count = sum(item["blocks"] for item in manifest["prefixes"].values())
        for _ in range(count):
            planes = []
            for width in page_layout.plane_bytes:
                raw = source.read(width)
                if len(raw) != width:
                    raise ValueError("truncated ND snapshot")
                planes.append(np.frombuffer(raw, dtype=np.uint16).reshape(BLOCK_TOKENS, -1, 16)
                              .transpose(1, 0, 2).tobytes())
            page = b"".join(planes)
            if in_place:
                source.seek(-len(page), 1)
            native.write(page)
            sidecar.write(page_layout.pack(page, suffix=True))
            prefix_digests.append(hashlib.sha256(page_layout.pack(page)).hexdigest())
        if source.read(1):
            raise ValueError("extra bytes in the ND snapshot")
    if in_place:
        source_file.rename(native_file)
    manifest["nz_prefix"] = {"tokens": PREFIX_TOKENS, "digests": prefix_digests}
    write_json(manifest, nz / "manifest.json")
