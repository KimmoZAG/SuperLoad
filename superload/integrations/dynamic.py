"""Append-only TP2 snapshots at actual Qwen3.5 prefill boundaries."""

import json
import os
from collections import OrderedDict
from dataclasses import asdict, dataclass
from operator import index
from pathlib import Path

from .hybrid import PAGE, pages_for
from .prefix_store import prefix_key

BLOCK = 2048
STATE_BYTES = 30 * (PAGE + 24576)


def payload_bytes(tokens):
    return tokens * 10240 + STATE_BYTES


def eligible(request):
    return (request.cache_salt is None and bool(request.prompt_token_ids)
            and not request.mm_features and request.lora_request is None
            and request.prompt_embeds is None and not request.num_preemptions)


class RecentPrefixes:
    """Bound the scheduler's volatile history independently of the disk index."""

    def __init__(self, stride, limit=4096):
        self.stride = stride
        self.limit = limit
        self.keys = OrderedDict()

    def observe(self, tokens):
        n = len(tokens)
        target = DynamicConfig.boundary_for(n, self.stride)
        if not target:
            return False
        # Longer prompts can establish prior demand for a later, shorter prefix.
        seen = prefix_key(tokens, target) in self.keys
        for length in range(self.stride, min(n + 1, BLOCK), self.stride):
            self._touch(prefix_key(tokens, length))
        for length in range(BLOCK, n + 1, BLOCK):
            self._touch(prefix_key(tokens, length))
        return seen

    def _touch(self, key):
        self.keys[key] = None
        self.keys.move_to_end(key)
        if len(self.keys) > self.limit:
            self.keys.popitem(last=False)


@dataclass(frozen=True)
class Entry:
    key: str
    tokens: int
    first_page: int

    @property
    def blocks(self):
        return pages_for(payload_bytes(self.tokens))


def atomic_json(path, obj):
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as out:
            json.dump(obj, out, sort_keys=True)
            out.flush()
            os.fsync(out.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def exclusive(path):
    # The supported serving platform is Linux. Locks expire on worker exit.
    import fcntl

    handle = path.open("a+b")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError(f"dynamic store already in use: {path}") from None
    return handle


class DynamicConfig:
    def __init__(self, options, identity):
        self.capacity = index(options["dynamic_store_mib"])
        self.stride = index(options.get("snapshot_stride", BLOCK))
        self.writable = options.get("write_back", True)
        self.admission = options.get("admission", "always")
        self.threshold = options.get("admission_threshold_pct", 50)
        self.minimum = options.get("write_min_tokens", 0)
        self.write_budget = options.get("write_budget_mib")
        if "write_budget_mib" in options and (
                not self.writable or type(self.write_budget) is not int or self.write_budget < 0):
            raise ValueError("write_budget_mib requires write_back and a nonnegative integer")
        self.async_pages = options.get("async_write_mib", 0)
        if any(type(v) is not int or v < 0 for v in (self.minimum, self.async_pages)):
            raise ValueError("write_min_tokens and async_write_mib must be nonnegative integers")
        if not self.writable and (self.minimum or self.async_pages):
            raise ValueError("write options require write_back")
        if self.admission not in ("always", "second_touch", "adaptive"):
            raise ValueError("admission must be always, second_touch or adaptive")
        if self.admission == "adaptive":
            if not self.writable or type(self.threshold) is not int or not 1 <= self.threshold < 100:
                raise ValueError("adaptive admission requires writes and a threshold of 1..99 percent")
        elif "admission_threshold_pct" in options:
            raise ValueError("admission_threshold_pct requires adaptive admission")
        if (self.capacity < 1 or self.stride not in (128, 256, 512, 1024, BLOCK)
                or not isinstance(self.writable, bool)):
            raise ValueError("invalid dynamic_store_mib, snapshot_stride or write_back")
        self.root = Path(options["path"])
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest = self.root / "dynamic-index.json"
        self.header = dict(schema=1, identity=identity, stride=self.stride, capacity=self.capacity)

    @staticmethod
    def boundary_for(length, stride):
        # Preserve vLLM's normal last full block for long prompts.
        stride = stride if length < BLOCK else BLOCK
        return length // stride * stride

    def boundary(self, length):
        return self.boundary_for(length, self.stride)

    def may_write(self, request, index=None):
        if not self.writable or not eligible(request):
            return False
        boundary = self.boundary(len(request.prompt_token_ids))
        if not boundary or boundary < self.minimum:
            return False
        if self.admission == "adaptive":
            # Allocated pages include earlier, unpublished reservations in this step.
            if index is None:
                raise ValueError("adaptive admission needs the scheduler index")
            if getattr(request, "resumable", False):
                return False
            if index.pages * 100 < self.threshold * self.capacity:
                return True
        return self.admission == "always" or getattr(request, "_superload_reused", False)


class DynamicIndex:
    """Scheduler is the only allocator. Readers never see in-progress writes."""

    def __init__(self, config):
        self.config = config
        self.entries = {}
        self.pending = {}
        self.acknowledged = set()
        self.reserved_mib = 0
        self.lengths = set()
        self.pages = 0
        self.history = (RecentPrefixes(config.stride)
                        if config.writable and config.admission in ("second_touch", "adaptive") else None)
        self.lock = exclusive(config.root / "dynamic-index.lock")
        try:
            if config.manifest.exists():
                data = json.loads(config.manifest.read_bytes())
                if data["header"] != config.header:
                    raise ValueError("incompatible dynamic store")
                for item in data["entries"]:
                    entry = Entry(**item)
                    if (entry.first_page != self.pages or entry.key in self.entries
                            or entry.tokens < 1 or config.boundary(entry.tokens) != entry.tokens
                            or self.pages + entry.blocks > config.capacity):
                        raise ValueError("invalid dynamic extent")
                    self.entries[entry.key] = entry
                    self.lengths.add(entry.tokens)
                    self.pages += entry.blocks
            elif not config.writable:
                raise FileNotFoundError(config.manifest)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.lock.close()

    def match(self, tokens):
        for length in sorted(self.lengths, reverse=True):
            if length < len(tokens):
                key = prefix_key(tokens, length)
                if key in self.entries and self.entries[key].tokens == length:
                    return key, length
        return None

    def candidate(self, tokens):
        length = self.config.boundary(len(tokens))
        if not self.config.writable or not length or length < self.config.minimum:
            return None
        entry = Entry(prefix_key(tokens, length), length, self.pages)
        limit = self.config.async_pages
        if self.config.write_budget is not None and self.reserved_mib + entry.blocks > self.config.write_budget:
            return None
        if limit and entry.blocks + sum(e.blocks for e in self.pending.values()) > limit:
            return None
        if (entry.key in self.entries or entry.key in self.pending
                or self.pages + entry.blocks > self.config.capacity):
            return None
        return entry

    def reserve(self, tokens, end):
        if self.acknowledged:
            raise RuntimeError("cannot extend an acknowledged snapshot batch")
        entry = self.candidate(tokens)
        if entry is None or end != entry.tokens:
            return None
        self.pending[entry.key] = entry
        # Charge padded pages at allocation. A lost acknowledgement does not
        # prove a worker did not write, so published/evicted pages never refund.
        self.reserved_mib += entry.blocks
        self.pages += entry.blocks
        return entry

    def acknowledge(self, ranks, entries):
        """Asynchronous workers may report the same batch in different steps."""
        if (not ranks or len(set(ranks)) != len(ranks) or not set(ranks) <= {0, 1}
                or self.acknowledged.intersection(ranks) or not entries
                or tuple(self.pending.values()) != entries):
            raise RuntimeError("invalid asynchronous TP2 snapshot acknowledgement")
        self.acknowledged.update(ranks)
        if self.acknowledged == {0, 1}:
            self.publish((0, 1), entries)
            self.acknowledged.clear()

    def publish(self, ranks, entries):
        if set(ranks) != {0, 1} or not entries or tuple(self.pending.values()) != entries:
            raise RuntimeError("incomplete or mismatched TP2 snapshot acknowledgement")
        updated = self.entries | self.pending
        atomic_json(self.config.manifest, dict(header=self.config.header,
                                               entries=[asdict(e) for e in updated.values()]))
        self.entries = updated
        self.pending.clear()
        self.lengths.update(e.tokens for e in entries)


class DynamicShard:
    """A fixed sparse file preserves reader offsets and immutable LRU keys."""

    def __init__(self, config, rank, layout):
        self.file = config.root / f"dynamic-rank{rank}.bin"
        info = self.file.with_suffix(".json")
        self.capacity = config.capacity
        self.lock = exclusive(self.file.with_suffix(".lock"))
        try:
            metadata = dict(header=config.header, rank=rank, layout=layout)
            if info.exists():
                if json.loads(info.read_bytes()) != metadata or self.file.stat().st_size != self.capacity * PAGE:
                    raise ValueError("incompatible dynamic rank layout or capacity")
            else:
                if config.manifest.exists() or not config.writable:
                    raise ValueError("missing dynamic rank file")
                with self.file.open("xb") as out:
                    out.truncate(self.capacity * PAGE)
                    os.fsync(out.fileno())
                atomic_json(info, metadata)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.lock.close()

    def write(self, entry, parts):
        if entry.first_page < 0 or entry.first_page + entry.blocks > self.capacity:
            raise ValueError("dynamic snapshot outside the rank file")
        left = payload_bytes(entry.tokens)
        with self.file.open("r+b") as out:
            out.seek(entry.first_page * PAGE)
            for part in parts:
                left -= len(part)
                if left < 0:
                    raise ValueError("oversized dynamic snapshot")
                out.write(part)
            if left:
                raise ValueError("incomplete dynamic snapshot")
            out.write(bytes(-payload_bytes(entry.tokens) % PAGE))
            out.flush()
            os.fsync(out.fileno())
