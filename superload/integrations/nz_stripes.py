"""Physical first-token-stripe offsets for native BF16 MLA NZ KV blocks."""

from dataclasses import dataclass


NZ_ROW_BYTES = 32
NATIVE_LAYOUT = "mla-bf16-nz16"


@dataclass(frozen=True)
class FirstStripe:
    block_tokens: int
    tokens: int
    plane_bytes: tuple[int, ...]

    def __post_init__(self):
        group_bytes = self.block_tokens * NZ_ROW_BYTES
        if not (0 < self.tokens < self.block_tokens and self.plane_bytes
                and all(size > 0 and size % group_bytes == 0 for size in self.plane_bytes)):
            raise ValueError("invalid BF16 NZ block or stripe geometry")

    @property
    def byte_count(self):
        return sum(self.plane_bytes) * self.tokens // self.block_tokens

    def spans(self, planes):
        plane_size = self.block_tokens * NZ_ROW_BYTES
        stripe_size = self.tokens * NZ_ROW_BYTES
        return tuple((base + offset, stripe_size)
                     for (base, _), size in zip(planes, self.plane_bytes, strict=True)
                     for offset in range(0, size, plane_size))

    def pack(self, page):
        if len(page) != sum(self.plane_bytes):
            raise ValueError("NZ page does not match the stripe geometry")
        stride = self.block_tokens * NZ_ROW_BYTES
        count = self.tokens * NZ_ROW_BYTES
        return b"".join(page[offset:offset + count] for offset in range(0, len(page), stride))


@dataclass
class ResidentPage:
    snapshot_page: int
    overwritten_until: int = 0

    def note_write(self, end):
        self.overwritten_until = max(self.overwritten_until, end)

    def can_repair(self, snapshot_page, stripe_tokens):
        return self.snapshot_page == snapshot_page and 0 < self.overwritten_until <= stripe_tokens

    def slot_state(self, snapshot_page, stripe_tokens):
        if self.snapshot_page != snapshot_page:
            return "different_page"
        if self.overwritten_until == 0:
            return "intact"
        if self.can_repair(snapshot_page, stripe_tokens):
            return "first_stripe_dirty"
        return "overwritten_beyond_first_stripe"
