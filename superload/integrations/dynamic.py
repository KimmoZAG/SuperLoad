"""TP2 snapshots at actual Qwen3.5 prefill boundaries."""

import json
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from operator import index
from pathlib import Path
from sys import float_info

from .hybrid import PAGE, pages_for
from .prefix_store import prefix_key
from .recycle import PagePool

BLOCK = 2048
STATE_BYTES = 30 * (PAGE + 24576)


def payload_bytes(tokens):
    return tokens * 10240 + STATE_BYTES


def eligible(request):
    return (request.cache_salt is None and bool(request.prompt_token_ids)
            and not request.mm_features and request.lora_request is None
            and request.prompt_embeds is None and not request.num_preemptions)


@dataclass(frozen=True)
class Hotspot:
    """Repeat distance counts eligible requests, not the number of prefix keys."""

    max_gap: int
    min_visits: int
    multiplier: int

    @classmethod
    def parse(cls, raw):
        if (not isinstance(raw, dict) or set(raw) != {"max_gap", "min_visits", "multiplier"}
                or any(type(n) is not int for n in raw.values())
                or not 1 <= raw["max_gap"] <= 4096 or not 3 <= raw["min_visits"] <= 4096
                or not 2 <= raw["multiplier"] <= 16):
            raise ValueError("write_hotspot requires max_gap, min_visits and multiplier")
        return cls(**raw)


class RecentPrefixes:
    """Bound the scheduler's volatile history independently of the disk index."""

    def __init__(self, stride, limit=4096, hotspot=None):
        self.stride = stride
        self.limit = limit
        self.keys = OrderedDict()
        self.hotspot = hotspot
        self.recent = {}
        self.epoch = 0

    def observe(self, tokens):
        return self.observe_count(tokens) > 0

    def observe_count(self, tokens):
        return self.observe_request(tokens)[0]

    def observe_request(self, tokens):
        self.epoch += 1
        n = len(tokens)
        target = DynamicConfig.boundary_for(n, self.stride)
        if not target:
            return 0, 0
        # Longer prompts can establish prior demand for a later, shorter prefix.
        key = prefix_key(tokens, target)
        seen = self.keys.get(key, 0)
        demand = seen
        if self.hotspot:
            demand = self._streak(key)
            if demand + 1 >= self.hotspot.min_visits:
                demand *= self.hotspot.multiplier
        for length in range(self.stride, min(n + 1, BLOCK), self.stride):
            self._touch(prefix_key(tokens, length))
        for length in range(BLOCK, n + 1, BLOCK):
            self._touch(prefix_key(tokens, length))
        return seen, demand

    def _streak(self, key):
        last, streak = self.recent.get(key, (0, 0))
        return streak if self.epoch - last <= self.hotspot.max_gap else 0

    def _touch(self, key):
        if self.hotspot:
            self.recent[key] = self.epoch, self._streak(key) + 1
        self.keys[key] = self.keys.get(key, 0) + 1
        self.keys.move_to_end(key)
        if len(self.keys) > self.limit:
            old, _ = self.keys.popitem(last=False)
            self.recent.pop(old, None)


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


class WriteProfile:
    """Require past demand to cover the measured cost of a new snapshot."""

    def __init__(self, rows):
        if not isinstance(rows, dict) or not rows:
            raise ValueError("expected a nonempty write_profile")
        self.break_even = {}
        for key, values in rows.items():
            if (not isinstance(key, str) or not key.isascii() or not key.isdecimal()
                    or key.startswith("0") or len(key) > 10 or not isinstance(values, dict)
                    or set(values) != {"gain_ms", "write_ms", "max_hits"}):
                raise ValueError("write_profile expects a length and gain_ms/write_ms/max_hits")
            gain, cost, limit = values["gain_ms"], values["write_ms"], values["max_hits"]
            if (any(type(v) not in (float, int) or not 0 <= v <= float_info.max for v in (gain, cost))
                    or not cost or type(limit) is not int or not 1 <= limit <= 4096):
                raise ValueError("invalid write_profile costs or reuse cap")
            self.break_even[int(key)] = gain, cost, limit

    def admits(self, length, previous):
        if length not in self.break_even:
            return False
        gain, cost, limit = self.break_even[length]
        return min(previous, limit) * gain > cost


class DynamicConfig:
    def __init__(self, options, identity):
        self.capacity = index(options["dynamic_store_mib"])
        self.stride = index(options.get("snapshot_stride", BLOCK))
        self.writable = options.get("write_back", True)
        self.eviction = options.get("eviction", "append")
        if self.eviction not in ("append", "fifo", "lru"):
            raise ValueError("eviction must be append, fifo or lru")
        if self.eviction != "append" and (not self.writable or options.get("host_cache_mib", 0)):
            raise ValueError("eviction requires write_back and host_cache_mib=0")
        self.reclaim_mib = options.get("async_reclaim_mib", 0)
        if (type(self.reclaim_mib) is not int or not 0 <= self.reclaim_mib <= self.capacity
                or (self.reclaim_mib and self.eviction == "append")):
            raise ValueError("async_reclaim_mib requires eviction and a target within capacity")
        self.low_mib = options.get("reclaim_low_mib", 0)
        if type(self.low_mib) is not int or not 0 <= self.low_mib <= self.reclaim_mib:
            raise ValueError("reclaim_low_mib must be within the asynchronous target")
        self.admission = options.get("admission", "always")
        self.threshold = options.get("admission_threshold_pct", 50)
        self.minimum = options.get("write_min_tokens", 0)
        self.write_budget = options.get("write_budget_mib")
        self.profile = None
        self.hotspot = None
        if "write_hotspot" in options:
            if "write_profile" not in options:
                raise ValueError("write_hotspot requires write_profile")
            self.hotspot = Hotspot.parse(options["write_hotspot"])
        if "write_profile" in options:
            if not self.writable:
                raise ValueError("write_profile requires write_back")
            self.profile = WriteProfile(options["write_profile"])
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
        field = "_superload_demand" if self.hotspot else "_superload_previous"
        if self.profile is not None and (getattr(request, "resumable", False)
                or not self.profile.admits(boundary, getattr(request, field, 0))):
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

    def __init__(self, config, prefixes=None):
        self.config = config
        self.prefixes = prefixes
        self.pool = None
        self.reclaimer = self.reclaiming = None
        self.reclaim_skips = 0
        self.early_reclaims = 0
        self.entries = {}
        self.pending = {}
        self.acknowledged = set()
        self.reserved_mib = 0
        self.lengths = set()
        self.pages = 0
        track = config.profile is not None or config.admission in ("second_touch", "adaptive")
        self.history = (RecentPrefixes(config.stride, hotspot=config.hotspot)
                        if config.writable and track else None)
        self.lock = exclusive(config.root / "dynamic-index.lock")
        try:
            if config.manifest.exists():
                data = json.loads(config.manifest.read_bytes())
                if data["header"] != config.header:
                    raise ValueError("incompatible dynamic store")
                recycled = data.get("recycled", False)
                if type(recycled) is not bool:
                    raise ValueError("invalid recycled flag")
                if recycled and config.writable and config.eviction == "append":
                    raise ValueError("recycled store requires eviction or offline compaction")
                for item in data["entries"]:
                    entry = Entry(**item)
                    if (type(entry.first_page) is not int or type(entry.tokens) is not int
                            or entry.first_page < 0 or entry.key in self.entries
                            or (not recycled and entry.first_page != self.pages)
                            or entry.tokens < 1 or config.boundary(entry.tokens) != entry.tokens
                            or entry.first_page + entry.blocks > config.capacity):
                        raise ValueError("invalid dynamic extent")
                    self.entries[entry.key] = entry
                    self.lengths.add(entry.tokens)
                    self.pages += entry.blocks
                if recycled:
                    end = 0
                    for entry in sorted(self.entries.values(), key=lambda e: e.first_page):
                        if entry.first_page < end:
                            raise ValueError("overlapping dynamic extents")
                        end = entry.first_page + entry.blocks
            elif not config.writable:
                raise FileNotFoundError(config.manifest)
            if config.eviction != "append":
                self.pool = PagePool(config.capacity, config.eviction, self.entries)
            if config.reclaim_mib:
                self.reclaimer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="superload-reclaim")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.lock.closed:
            return
        try:
            if self.reclaimer:
                self.reclaimer.shutdown(wait=True)
                self.poll_reclaim()
        finally:
            self.lock.close()

    def poll_reclaim(self):
        if self.reclaiming is not None:
            future, victims = self.reclaiming
            if not future.done():
                return False
            # Leave a failed job outstanding. No later publish can mask its error.
            future.result()
            self._release(victims)
            self.reclaiming = None
        return True

    def match(self, tokens):
        for length in sorted(self.lengths, reverse=True):
            if length < len(tokens):
                key = prefix_key(tokens, length)
                if key in self.entries and self.entries[key].tokens == length:
                    return key, length
        return None

    def candidate(self, tokens):
        plan = self._plan(tokens)
        return plan[0] if plan else None

    def _plan(self, tokens):
        if not self.poll_reclaim():
            return None
        length = self.config.boundary(len(tokens))
        if not self.config.writable or not length or length < self.config.minimum:
            return None
        entry = Entry(prefix_key(tokens, length), length, self.pages)
        limit = self.config.async_pages
        if self.config.write_budget is not None and self.reserved_mib + entry.blocks > self.config.write_budget:
            return None
        if limit and entry.blocks + sum(e.blocks for e in self.pending.values()) > limit:
            return None
        if entry.key in self.entries or entry.key in self.pending:
            return None
        if self.pool:
            placement = self.pool.plan(self.entries, self.pending, entry.blocks)
            if placement:
                page, victims = placement
                return Entry(entry.key, length, page), victims
        elif self.pages + entry.blocks <= self.config.capacity:
            return entry, ()
        return None

    def _commit(self, entries):
        data = dict(header=self.config.header, entries=[asdict(e) for e in entries.values()])
        if self.pool:
            data["recycled"] = True
        atomic_json(self.config.manifest, data)
        if self.pool:
            # Persist the rename before workers can overwrite an old extent.
            directory = os.open(self.config.root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)

    def _retire(self, victims):
        remaining = self.entries.copy()
        for entry in victims:
            del remaining[entry.key]
        if self.reclaimer:
            # Only the scheduler mutates the index. Keep the previous entries
            # hidden and their pages charged until the new directory is durable.
            future = self.reclaimer.submit(self._commit, remaining)
            self.reclaiming = future, victims
        else:
            self._commit(remaining)
            self._release(victims)
        self.entries = remaining
        self.lengths = {e.tokens for e in remaining.values()}
        if self.prefixes is not None:
            self.prefixes.invalidate({e.key for e in victims})

    def _release(self, victims):
        self.pages -= sum(e.blocks for e in victims)
        self.pool.retire(victims)

    def reserve(self, tokens, end):
        if self.acknowledged:
            raise RuntimeError("cannot extend an acknowledged snapshot batch")
        plan = self._plan(tokens)
        if not plan or end != plan[0].tokens:
            return None
        entry, victims = plan
        if victims:
            if self.reclaimer:
                # There can be only one manifest writer. Don't race a pending TP
                # acknowledgement or hold any request/device buffers for retry.
                self.reclaim_skips += 1
                if self.pending:
                    return None
                if self.config.reclaim_mib > entry.blocks:
                    larger = self.pool.plan(self.entries, self.pending, self.config.reclaim_mib)
                    if larger:
                        victims = larger[1]
                self._retire(victims)
                return None
            self._retire(victims)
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
        self._commit(updated)
        if self.pool:
            self.pool.order.update(dict.fromkeys(self.pending))
        self.entries = updated
        self.pending.clear()
        self.lengths.update(e.tokens for e in entries)
        if self.config.low_mib:
            self._prepare_gap(entries)

    def _prepare_gap(self, published):
        # Plan after publication, never while a rank is still writing. Keep the
        # entire new batch and every pinned reader, even if the target won't fit.
        keep = {entry.key for entry in published}
        minimum = self.pool.plan(self.entries, {}, self.config.low_mib, keep=keep)
        if not minimum or not minimum[1]:
            return
        target = self.pool.plan(self.entries, {}, self.config.reclaim_mib, keep=keep)
        self._retire((target or minimum)[1])
        self.early_reclaims += 1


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
