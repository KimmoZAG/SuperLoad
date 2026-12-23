"""Materialize native 128-token NZ stripes from an MLA snapshot."""

import hashlib
import json
import mmap
from contextlib import ExitStack

from superload.cli import write_json
from superload.integrations.nz_stripes import NATIVE_LAYOUT, NZ_STRIPE_TOKENS, NZPage
from superload.integrations.prefix_store import PrefixStore, page_keys, prefix_key


BLOCK_TOKENS = NZ_STRIPE_TOKENS
LEGACY_PREFIX_TOKENS = 64


def finalize_native_snapshot(root):
    """Record the stripe size for KV saved by the serving MLA NZ kernels."""
    path = root / "manifest.json"
    manifest = json.loads(path.read_bytes())
    if manifest.get("block_size") != BLOCK_TOKENS or not manifest["layout"] or any(
        len(plane) != 5 or plane[4] != NATIVE_LAYOUT for plane in manifest["layout"]
    ):
        raise ValueError("the seed worker did not save native 128-token MLA NZ stripes")
    manifest["nz_stripe_tokens"] = BLOCK_TOKENS
    temporary = path.with_suffix(".tmp")
    write_json(manifest, temporary)
    temporary.replace(path)


def index_native_aliases(root, seed_prompts):
    """Share file positions only when the causal prefix and full NZ bytes agree."""
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest.get("nz_stripe_tokens") != BLOCK_TOKENS:
        raise ValueError("native aliases require a complete NZ snapshot")
    store = PrefixStore(root, model=manifest["model"], block_size=BLOCK_TOKENS, indexed=True)
    size = store.page_bytes
    aliases = {}
    seen = {}
    extents = [
        (store.entries[prefix_key(prompt["token_ids"], prompt["blocks"] * BLOCK_TOKENS)].first_page, prompt)
        for prompt in seed_prompts
    ]
    extents.sort(key=lambda item: item[0])
    with store.file.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
        with memoryview(mapped) as data:
            for first, prompt in extents:
                tokens, count = prompt["token_ids"], prompt["blocks"]
                for offset, key in enumerate(page_keys(tokens, BLOCK_TOKENS, count)):
                    page = first + offset
                    canonical = seen.setdefault(key, page)
                    if page != canonical and data[page * size:(page + 1) * size] == (
                            data[canonical * size:(canonical + 1) * size]):
                        aliases[page] = canonical
    store.write_native_aliases(aliases)
    return aliases


def build_nz_snapshot(work, *, nd_name="nd-store", nz_name="nz-store", in_place=False, legacy_suffixes=False):
    import numpy as np

    nd = work / nd_name
    manifest = json.loads((nd / "manifest.json").read_bytes())
    layout = manifest["layout"]
    widths = tuple(plane[3] for plane in layout)
    if manifest.get("block_size", BLOCK_TOKENS) != BLOCK_TOKENS:
        raise ValueError("the MLA snapshot must use 128-token NZ stripes")
    legacy_layout = NZPage(BLOCK_TOKENS, LEGACY_PREFIX_TOKENS, widths) if legacy_suffixes else None
    nz = work / nz_name
    for entry in layout:
        _, shape, dtype, width = entry
        if (dtype != "torch.bfloat16" or len(shape) != 3 or shape[:2] != [BLOCK_TOKENS, 1]
                or shape[-1] <= 0 or shape[-1] % 16 or width != 2 * BLOCK_TOKENS * shape[-1]):
            raise ValueError("the snapshot is not standard BF16 MLA ND")
        entry.append(NATIVE_LAYOUT)
    nz.mkdir()
    source_file = nd / "kv.bin"
    native_file = nz / "kv.bin"
    if in_place:
        # Move the generated ND file out of its manifest before changing its layout.
        source_file = source_file.rename(nz / "kv.converting")
    prefix_digests = []
    with ExitStack() as stack:
        source = stack.enter_context(source_file.open("r+b" if in_place else "rb"))
        native = source if in_place else stack.enter_context(native_file.open("wb"))
        sidecar = stack.enter_context((nz / "suffixes.bin").open("wb")) if legacy_layout is not None else None
        count = sum(item["blocks"] for item in manifest["prefixes"].values())
        for _ in range(count):
            planes = []
            for width in widths:
                raw = source.read(width)
                if len(raw) != width:
                    raise ValueError("truncated ND snapshot")
                planes.append(np.frombuffer(raw, dtype=np.uint16).reshape(BLOCK_TOKENS, -1, 16)
                              .transpose(1, 0, 2).tobytes())
            page = b"".join(planes)
            if in_place:
                source.seek(-len(page), 1)
            native.write(page)
            if sidecar is not None:
                sidecar.write(legacy_layout.pack(page, suffix=True))
                prefix_digests.append(hashlib.sha256(legacy_layout.pack(page)).hexdigest())
        if source.read(1):
            raise ValueError("extra bytes in the ND snapshot")
    if in_place:
        source_file.rename(native_file)
    manifest["nz_stripe_tokens"] = BLOCK_TOKENS
    if legacy_layout is not None:
        manifest["nz_prefix"] = {"tokens": LEGACY_PREFIX_TOKENS, "digests": prefix_digests}
    write_json(manifest, nz / "manifest.json")
