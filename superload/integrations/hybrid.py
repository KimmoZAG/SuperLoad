"""Rank-private snapshots of all attention blocks and one terminal GDN state."""

from dataclasses import dataclass
from operator import index

from .prefix_store import prefix_key


PAGE = 1 << 20


@dataclass(frozen=True)
class Snapshot:
    request_id: str
    key: str
    blocks: tuple[tuple[int, ...], ...]
    tokens: int = 0
    first_page: int | None = None


def select_blocks(groups, state_groups, count, capacity):
    """Align mode has null placeholders before each GDN group's last block."""
    if count < 1 or len(groups) != len(state_groups):
        raise ValueError("wrong number of hybrid cache groups or blocks")
    selected = []
    used = set()
    for ids, state in zip(groups, state_groups):
        if len(ids) < count:
            raise ValueError("incomplete block allocation")
        blocks = tuple(ids[count-1:count] if state else ids[:count])
        for block in blocks:
            if not 0 < block < capacity or block in used:
                raise ValueError("null, duplicate or out-of-range destination block")
            used.add(block)
        selected.append(blocks)
    return tuple(selected)


def pages_for(size):
    return (size + PAGE - 1) // PAGE


def split_pages(spans):
    """Divide the ordered destination byte stream into fixed-size I/O pages."""
    page = []
    left = PAGE
    for address, size in spans:
        if size <= 0 or address <= 0:
            raise ValueError("invalid hybrid cache span")
        while size:
            part = min(size, left)
            page.append((address, part))
            address += part
            size -= part
            left -= part
            if not left:
                yield tuple(page)
                page = []
                left = PAGE
    if page:
        raise ValueError("hybrid snapshot needs page padding")


class ReleaseWindow:
    """Group local completions by a fixed, non-sliding admission window."""

    def __init__(self, milliseconds):
        self.duration = index(milliseconds) * 1_000_000
        if self.duration < 0:
            raise ValueError("release_window_ms must be nonnegative")
        self.deadline = 0

    def admit(self, now):
        if not self.duration:
            return 0
        if now >= self.deadline:
            self.deadline = now + self.duration
        return self.deadline

    @staticmethod
    def ready(entries, now):
        ready = {}
        groups = {}
        for key, deadline, done in entries:
            if not deadline:
                if done:
                    ready[key] = 1
            elif now >= deadline:
                groups.setdefault(deadline, []).append((key, done))
        for group in groups.values():
            if all(done for _, done in group):
                ready.update((key, len(group)) for key, _ in group)
        return ready


class HybridIndex:
    """PrefixStore extents count physical I/O pages, never vLLM token blocks."""

    def __init__(self, shards):
        if len(shards) != 2:
            raise ValueError("expected exactly two TP shards")
        first = shards[0]
        for shard in shards:
            if (shard.page_bytes != PAGE or shard.block_size != first.block_size
                    or shard.layout != first.layout or shard.entries != first.entries):
                raise ValueError("inconsistent SuperLoad TP shards")
        attention = first.layout["attention_bytes"]
        state = first.layout["state_bytes"]
        if attention < PAGE or attention % PAGE or state <= 0 or not first.entries:
            raise ValueError("invalid hybrid layout or empty prefix store")
        self.lengths = {}
        for key, extent in first.entries.items():
            count, remainder = divmod(extent.blocks - pages_for(state), attention // PAGE)
            if count < 1 or remainder:
                raise ValueError("invalid hybrid snapshot length")
            self.lengths[key] = count * first.block_size
        self.candidates = sorted(set(self.lengths.values()), reverse=True)

    def match(self, tokens):
        for length in self.candidates:
            if length < len(tokens):
                key = prefix_key(tokens, length)
                if self.lengths.get(key) == length:
                    return key, length
        return None
