"""Rank-private snapshots of all attention blocks and one terminal GDN state."""

from collections import OrderedDict
from dataclasses import dataclass
from operator import index

from .prefix_store import prefix_key


PAGE = 1 << 20
DEFAULT_PREFIX_WAIT_MS = 500


@dataclass(frozen=True)
class Snapshot:
    request_id: str
    key: str
    blocks: tuple[tuple[int, ...], ...]
    tokens: int = 0
    first_page: int | None = None
    cached_tokens: int = 0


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
    """Divide the destination stream into pages, with None for bytes already in HBM."""
    page = []
    left = PAGE
    for address, size in spans:
        if size <= 0 or (address is not None and address <= 0):
            raise ValueError("invalid hybrid cache span")
        while size:
            part = min(size, left)
            page.append((address, part))
            if address is not None:
                address += part
            size -= part
            left -= part
            if not left:
                yield tuple(page)
                page = []
                left = PAGE
    if page:
        raise ValueError("hybrid snapshot needs page padding")


def reload_pages(first_page, spans, padding):
    """Omit resident pages without shifting the layout or fetching padding on its own."""
    if padding:
        spans = (*spans, (None, padding))
    return tuple((first_page + i, page) for i, page in enumerate(split_pages(spans))
                 if any(address is not None for address, _ in page))


def matching_attention_prefix(path, layout, donor_page, target_page, donor_blocks, target_blocks):
    """Compare the donor's attention bytes with the same causal prefix in the target file."""
    donor_offset = donor_page * PAGE
    target_offset = target_page * PAGE
    with path.open("rb") as source:
        for _, _, state, _, _, size in layout:
            if state:
                donor_offset += size
                target_offset += size
                continue
            count = donor_blocks * size
            source.seek(donor_offset)
            donor = source.read(count)
            source.seek(target_offset)
            if len(donor) != count or donor != source.read(count):
                return False
            donor_offset += count
            target_offset += target_blocks * size
    return True


class PendingHybridPrefixes:
    """Track TP-published snapshots and verified pairs of immutable cache entries."""

    def __init__(self, block_size, wait_ms):
        self.block_size = block_size
        self.wait_ns = index(wait_ms) * 1_000_000
        if self.wait_ns < 0:
            raise ValueError("prefix_wait_ms must be nonnegative")
        self.loads = {}
        self.deadlines = {}
        self.resident = {}
        self.verified = OrderedDict()

    def record(self, transfer):
        if transfer.tokens % self.block_size == 0:
            self.loads[transfer.request_id] = transfer

    def should_wait(self, request_id, tokens, cached_tokens, target_tokens, now, compatible):
        if not self.wait_ns or self.deadlines.get(request_id, now + 1) <= now:
            return False
        for producer in self.loads.values():
            end = producer.tokens
            if (producer.request_id != request_id and cached_tokens < end <= target_tokens
                    and end - producer.cached_tokens <= target_tokens - cached_tokens
                    and prefix_key(tokens, end) == producer.key and compatible(producer)):
                self.deadlines.setdefault(request_id, now + self.wait_ns)
                return True
        return False

    def discard(self, request_id):
        self.loads.pop(request_id, None)
        self.deadlines.pop(request_id, None)

    def invalidate(self, keys):
        # A TP completion may precede the callback that publishes HBM blocks.
        for request_id, transfer in list(self.loads.items()):
            if transfer.key in keys:
                self.discard(request_id)
        for block, (transfer, _) in list(self.resident.items()):
            if transfer.key in keys:
                del self.resident[block]
        for pair in list(self.verified):
            if any(key in keys for key in pair):
                del self.verified[pair]

    @staticmethod
    def _signature(groups, states, count):
        selected = []
        state_block_id = None
        if len(groups) != len(states):
            return None
        for group, state in zip(groups, states):
            if len(group) < count:
                return None
            for block in group[count - 1:count] if state else group[:count]:
                if block.block_hash is None:
                    return None
                selected.append((block.block_id, block.block_hash))
                if state:
                    state_block_id = block.block_id
        return state_block_id, selected

    def publish(self, request_id, groups, states):
        transfer = self.loads.get(request_id)
        self.discard(request_id)
        if transfer is not None:
            signature = self._signature(groups, states, transfer.tokens // self.block_size)
            if signature is not None:
                block_id, blocks = signature
                self.resident[block_id] = (transfer, blocks)

    def verified_donor(self, groups, states, cached_tokens):
        signature = self._signature(groups, states, cached_tokens // self.block_size)
        if signature is not None:
            block_id, blocks = signature
            entry = self.resident.get(block_id)
            if entry is not None:
                donor, recorded = entry
                # A vLLM block identifier can be recycled, even for identical
                # tokens. Its hash object is replaced on each publication.
                if (cached_tokens == donor.tokens and len(blocks) == len(recorded)
                        and all(a == b and x is y for (a, x), (b, y) in zip(blocks, recorded))):
                    return donor
        return None

    def compare(self, donor_key, target_key, verify):
        pair = donor_key, target_key
        if pair not in self.verified:
            self.verified[pair] = verify()
            if len(self.verified) > 4096:
                self.verified.popitem(last=False)
        else:
            self.verified.move_to_end(pair)
        return self.verified[pair]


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
        self.shards = tuple(shards)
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
