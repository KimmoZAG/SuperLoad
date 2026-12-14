"""Native MLA NZ stripe identity and historical half-page geometry."""

from dataclasses import dataclass


NZ_ROW_BYTES = 32
NATIVE_LAYOUT = "mla-bf16-nz16"
NZ_STRIPE_TOKENS = 128
HALF_PAGE_REUSE_MODES = ("hbm", "staged", "hybrid")
NZ_REUSE_MODES = ("native", "full", *HALF_PAGE_REUSE_MODES)


class PendingNZStripes:
    """Track loads that vLLM can publish as native prefix-cache blocks."""

    def __init__(self):
        self._loads = {}

    def record(self, request_id, hashes, blocks):
        if len(hashes) != len(blocks):
            raise ValueError("expected a prefix hash for each in-flight NZ stripe")
        if hashes:
            self._loads[request_id] = (hashes, blocks)

    def should_wait(self, request_id, first_hash, stripe_count):
        # Wait at request granularity, so the producer's private tail counts too.
        return any(producer != request_id and len(hashes) <= stripe_count and first_hash in hashes
                   for producer, (hashes, _) in self._loads.items())

    def discard(self, request_id):
        self._loads.pop(request_id, None)

    def discard_invalid(self, invalid_blocks):
        for request_id, (_, blocks) in tuple(self._loads.items()):
            if any(block in invalid_blocks for block in blocks):
                self.discard(request_id)


@dataclass(frozen=True)
class NZPrefixKey:
    shared: bytes
    page: bytes


@dataclass(frozen=True)
class NZPage:
    block_tokens: int
    prefix_tokens: int
    plane_bytes: tuple[int, ...]

    def __post_init__(self):
        if (not 0 < self.prefix_tokens < self.block_tokens or not self.plane_bytes
                or any(size <= 0 or size % self.group_bytes for size in self.plane_bytes)):
            raise ValueError("invalid BF16 NZ page geometry")

    @property
    def group_bytes(self):
        return self.block_tokens * NZ_ROW_BYTES

    @property
    def prefix_row_bytes(self):
        return self.prefix_tokens * NZ_ROW_BYTES

    @property
    def page_bytes(self):
        return sum(self.plane_bytes)

    @property
    def prefix_bytes(self):
        return self.page_bytes * self.prefix_tokens // self.block_tokens

    @property
    def suffix_bytes(self):
        return self.page_bytes - self.prefix_bytes

    def spans(self, planes, *, suffix=False):
        begin = self.prefix_row_bytes if suffix else 0
        size = self.group_bytes - self.prefix_row_bytes if suffix else self.prefix_row_bytes
        return tuple((base + offset + begin, size)
                     for (base, _), width in zip(planes, self.plane_bytes, strict=True)
                     for offset in range(0, width, self.group_bytes))

    def pack(self, page, *, suffix=False):
        if len(page) != self.page_bytes:
            raise ValueError("NZ data does not match the page geometry")
        begin = self.prefix_row_bytes if suffix else 0
        end = self.group_bytes if suffix else self.prefix_row_bytes
        return b"".join(page[offset + begin:offset + end]
                        for offset in range(0, len(page), self.group_bytes))

    def restore(self, target, prefix, suffix):
        head = self.prefix_row_bytes
        tail = self.group_bytes - head
        for group, offset in enumerate(range(0, self.page_bytes, self.group_bytes)):
            target[offset:offset + head] = prefix[group * head:(group + 1) * head]
            target[offset + head:offset + self.group_bytes] = suffix[group * tail:(group + 1) * tail]
