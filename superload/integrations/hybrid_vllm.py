"""Experimental vLLM 0.23 Ascend TP2 connector for Qwen3.5-35B-A3B text."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns

import torch
import torch_npu
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole, KVConnectorWorkerMetadata, SupportsHMA,
)
from vllm.distributed.parallel_state import get_tensor_model_parallel_rank
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

from .. import Ascend, Geometry, ReloadScheduler
from ..plugin import kill_switch_active, note_runtime_effective
from .dynamic import DynamicConfig, DynamicIndex, DynamicShard, Entry, eligible, payload_bytes
from .hybrid import (
    DEFAULT_PREFIX_WAIT_MS, PAGE, HybridIndex, PendingHybridPrefixes, ReleaseWindow,
    Snapshot, matching_attention_prefix, pages_for, reload_pages, select_blocks,
)
from .prefix_store import PrefixStore, prefix_key
from .reload_cost import QueuedReloadBudget, ReloadBudget, ReloadCosts
from .writeback import SnapshotWriter, pipeline_enabled
from .prefill import policy as prefill_policy
from .dispatch import ReloadOrder


@dataclass
class HybridMetadata(KVConnectorMetadata):
    transfers: list[Snapshot]
    saves: list[Snapshot]


@dataclass
class WriteAck(KVConnectorWorkerMetadata):
    ranks: tuple[int, ...]
    entries: tuple[Entry, ...]
    samples: tuple[tuple[str, int, int, float], ...] = ()

    def aggregate(self, other):
        if ((self.entries and other.entries and self.entries != other.entries)
                or set(self.ranks).intersection(other.ranks)):
            raise RuntimeError("inconsistent dynamic snapshot acknowledgements")
        return WriteAck(self.ranks + other.ranks, self.entries or other.entries,
                        self.samples + other.samples)


class SuperLoadHybridConnector(KVConnectorBase_V1, SupportsHMA):
    """Use vLLM's all-worker completion barrier before exposing a cache hit."""

    reload_order = None

    def __init__(self, vllm_config, role, kv_cache_config):
        if kill_switch_active():
            raise RuntimeError("SuperLoad is disabled by VLLM_HUST_SUPERLOAD_KILL_SWITCH")
        super().__init__(vllm_config, role, kv_cache_config)
        parallel = vllm_config.parallel_config
        cache = vllm_config.cache_config
        model = vllm_config.model_config
        if (parallel.world_size != 2 or parallel.tensor_parallel_size != 2
                or parallel.data_parallel_size != 1 or vllm_config.speculative_config
                or not cache.enable_prefix_caching or cache.mamba_cache_mode != "align"
                or cache.block_size != 2048 or model.dtype != torch.bfloat16
                or model.hf_config.model_type != "qwen3_5_moe" or vllm_config.lora_config
                or not model.enforce_eager or parallel.decode_context_parallel_size != 1
                or parallel.prefill_context_parallel_size != 1
                or vllm_config.scheduler_config.disable_hybrid_kv_cache_manager):
            raise ValueError("expected Qwen3.5 MoE BF16, TP2, aligned HMA with prefix caching, no LoRA/MTP")
        self.groups = kv_cache_config.kv_cache_groups
        self.states = tuple(isinstance(g.kv_cache_spec, MambaSpec) for g in self.groups)
        if sorted((state, len(g.layer_names)) for state, g in zip(self.states, self.groups)) != [
                (False, 10), (True, 10), (True, 10), (True, 10)]:
            raise ValueError("expected 10 full attention and 30 GDN layers in four groups")
        for group, state in zip(self.groups, self.states):
            spec = group.kv_cache_spec
            if (spec.block_size != cache.block_size
                    or (state and spec.mamba_cache_mode != "align")
                    or (not state and not isinstance(spec, FullAttentionSpec))):
                raise ValueError(f"unsupported hybrid KV group: {spec}")
        self.block_size = cache.block_size
        self.identity = f"hybrid-v1:{model.model}:{model.revision}:{model.dtype}:{cache.cache_dtype}:tp2"
        from vllm import envs
        if envs.VLLM_BATCH_INVARIANT:
            # Preserve the existing default key but never mix numerical modes.
            self.identity += ":batch-invariant"
        self.options = self._kv_transfer_config.kv_connector_extra_config
        self.mode = self.options.get("mode", "load")
        self.pipeline_writes = pipeline_enabled(self.options, self.mode)
        self.prefill_policy = prefill_policy(self.options, self.mode)
        self.policy = self.options.get("policy", "superload")
        self.span_upload = self.options.get("span_upload", False)
        if type(self.span_upload) is not bool:
            raise ValueError("span_upload must be a boolean")
        costs = ReloadCosts.parse(self.options, self.mode)
        self.reload_order = ReloadOrder(self.options, self.mode, costs)
        if self.mode not in ("seed", "load", "dynamic") or self.policy not in ("fifo", "superload"):
            raise ValueError("expected seed/load/dynamic mode and fifo/superload policy")
        self.prefix_reuse = self.options.get("prefix_reuse", self.policy == "superload")
        if not isinstance(self.prefix_reuse, bool):
            raise ValueError("prefix_reuse must be a boolean")
        self.pending_prefixes = None
        self.lookup_prefix_blocks = None
        if role == KVConnectorRole.SCHEDULER and self.mode != "seed" and self.prefix_reuse:
            self.pending_prefixes = PendingHybridPrefixes(
                self.block_size, self.options.get("prefix_wait_ms", DEFAULT_PREFIX_WAIT_MS))
        self.dynamic = None
        if self.mode != "dynamic" and {"eviction", "async_reclaim_mib", "reclaim_low_mib"} & self.options.keys():
            raise ValueError("eviction requires dynamic mode")
        self.writer = None
        if self.mode != "dynamic" and (self.options.get("admission") == "adaptive" or
                {"async_write_mib", "write_min_tokens", "admission_threshold_pct",
                 "write_budget_mib", "write_profile", "write_hotspot"} & self.options.keys()):
            raise ValueError("write options require dynamic mode")
        self.write_candidates = {}
        self.ack = None
        if self.mode == "dynamic":
            if vllm_config.scheduler_config.async_scheduling:
                raise ValueError("dynamic snapshots require --no-async-scheduling")
            self.dynamic = DynamicConfig(self.options, self.identity)
            if role == KVConnectorRole.SCHEDULER:
                self.index = DynamicIndex(self.dynamic, self.pending_prefixes)
        self.pending = []
        self.active = {}
        self.service_samples = [] if getattr(costs, "feedback", None) else None
        self.window = ReleaseWindow(self.options.get("release_window_ms", 0))
        self.stats = self.scheduler = None
        if role == KVConnectorRole.SCHEDULER and self.mode == "load":
            self.index = HybridIndex([self._open(rank) for rank in range(2)])
        self.budget = None
        self.decisions = None
        if role == KVConnectorRole.SCHEDULER and costs is not None:
            self.budget = (QueuedReloadBudget(costs, self.options["reload_max_pending_mib"])
                           if self.options.get("reload_policy") == "queued_cost" else ReloadBudget(costs))
            if path := self.options.get("stats_path"):
                self.decisions = open(f"{path}.decisions.jsonl", "a", encoding="utf-8", buffering=1)

    def _open(self, rank):
        return PrefixStore(Path(self.options["path"]) / f"tp2-rank{rank}",
                           model=f"{self.identity}:{rank}", block_size=self.block_size,
                           create=self.mode == "seed")

    def register_kv_caches(self, kv_caches):
        self.rank = get_tensor_model_parallel_rank()
        if not self.dynamic:
            self.store = self._open(self.rank)
        self.planes = []
        layout = []
        totals = [0, 0]
        names = set()
        for i, (group, state) in enumerate(zip(self.groups, self.states)):
            for name in sorted(group.layer_names):
                pair = kv_caches[name]
                if name in names or not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(f"invalid hybrid tensor pair for {name}")
                names.add(name)
                for tensor in pair:
                    if (tensor.device.type != "npu" or not tensor.is_contiguous()
                            or tensor.ndim < 2 or torch_npu.get_npu_format(tensor) != 2):
                        raise ValueError(f"expected ND plane for {name}: {tensor.shape}, {tensor.stride()}")
                    # Ascend exposes 16 contiguous 128-token rows per logical attention block.
                    rows = 1 if state else self.block_size // tensor.shape[1]
                    if ((not state and rows * tensor.shape[1] != self.block_size)
                            or tensor.shape[0] < self._kv_cache_config.num_blocks * rows):
                        raise ValueError(f"incompatible block geometry for {name}: {tensor.shape}")
                    size = rows * tensor.stride(0) * tensor.element_size()
                    self.planes.append((i, tensor, size))
                    totals[state] += size
                    layout.append([i, name, state, list(tensor.shape[1:]), str(tensor.dtype), size])
        if names != set(kv_caches) or totals != [20 * PAGE, 30 * (PAGE + 24576)]:
            raise ValueError(f"unexpected Qwen3.5-35B-A3B TP2 layout: {totals}, {len(names)} layers")
        descriptor = dict(planes=layout, attention_bytes=totals[0], state_bytes=totals[1])
        if self.dynamic:
            self.store = DynamicShard(self.dynamic, self.rank, descriptor)
            if self.dynamic.async_pages:
                self.writer = SnapshotWriter(self.store, self.dynamic.async_pages, pipeline=self.pipeline_writes)
        else:
            if self.store.entries and (self.store.layout != descriptor or self.store.page_bytes != PAGE):
                raise ValueError("hybrid store does not match worker layout")
            self.store.layout = descriptor
            self.store.page_bytes = PAGE
        self.device = self.planes[0][1].device
        self.acl = Ascend(self.device.index)
        if self.mode != "seed":
            chunk_pages = self.options.get("chunk_pages", 8)
            min_chunk_pages = self.options.get("min_chunk_pages")
            if (min_chunk_pages is None and self.policy == "superload"
                    and not {"first_chunk_pages", "tail_chunk_pages"} & self.options.keys()):
                min_chunk_pages = min(2, chunk_pages)
            self.scheduler = ReloadScheduler(
                self.store.file, geometry=Geometry(layers=1, heads=1, head_dim=1,
                                                   tokens=PAGE // 2, dtype_bytes=1),
                device=self.acl, io=self.options.get("io", "direct"), policy=self.policy,
                host_cache_pages=self.options.get("host_cache_mib", 0),
                read_workers=self.options.get("read_workers", 1),
                short_pages=self.options.get("short_pages", 51),
                chunk_pages=chunk_pages,
                first_chunk_pages=self.options.get("first_chunk_pages"),
                tail_chunk_pages=self.options.get("tail_chunk_pages"),
                buffer_pages=self.options.get("buffer_pages"),
                min_chunk_pages=min_chunk_pages,
            )
            self.scheduler.__enter__()
            if path := self.options.get("stats_path"):
                self.stats = open(f"{path}.rank{self.rank}.jsonl", "a", encoding="utf-8", buffering=1)

    def _reload_estimate(self, request, length):
        return self.budget.estimate(length)

    def bind_prefix_blocks(self, lookup):
        self.lookup_prefix_blocks = lookup

    def prefix_published(self, request, groups, success):
        if self.pending_prefixes is not None:
            if success:
                self.pending_prefixes.publish(request.request_id, groups, self.states)
            else:
                self.pending_prefixes.discard(request.request_id)

    def _matching_attention(self, donor, target):
        target_key, target_tokens = target
        if donor.key == target_key:
            return True
        if self.lookup_prefix_blocks is None:
            return False

        def verify():
            for rank in range(2):
                if self.dynamic:
                    index = self.index.entries
                    path = Path(self.options["path"]) / f"dynamic-rank{rank}.bin"
                    layout = json.loads(path.with_suffix(".json").read_bytes())["layout"]
                else:
                    shard = self.index.shards[rank]
                    index, path, layout = shard.entries, shard.file, shard.layout
                if not matching_attention_prefix(path, layout["planes"], index[donor.key].first_page,
                                                 index[target_key].first_page, donor.tokens // self.block_size,
                                                 target_tokens // self.block_size):
                    return False
            return True

        return self.pending_prefixes.compare(donor.key, target_key, verify)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        request._superload_match = None
        if self.budget:
            # vLLM can retry a lookup after running out of scheduling capacity.
            request._superload_estimate = None
        if self.mode == "seed" and request.cache_salt is not None:
            raise ValueError("cannot seed a shared store from a salted request")
        if (self.mode == "seed" or not request.prompt_token_ids
                or request.mm_features or request.lora_request or request.cache_salt is not None
                or request.prompt_embeds is not None):
            return 0, False
        if num_computed_tokens and (not self.prefix_reuse or num_computed_tokens % self.block_size):
            return 0, False
        if self.dynamic and not eligible(request):
            return 0, False
        hit = self.index.match(request.prompt_token_ids)
        if hit is None or hit[1] <= num_computed_tokens:
            return 0, False
        if num_computed_tokens:
            if self.lookup_prefix_blocks is None:
                return 0, False
            groups = self.lookup_prefix_blocks(request, num_computed_tokens)
            donor = self.pending_prefixes.verified_donor(groups, self.states, num_computed_tokens)
            if donor is None or not self._matching_attention(donor, hit):
                return 0, False
        count = hit[1] - num_computed_tokens
        if self.budget:
            quote = self._reload_estimate(request, count)
            request._superload_estimate = quote
            if quote is not None and not quote.reload:
                return 0, False
        if (self.pending_prefixes is not None and not request.skip_reading_prefix_cache
                and self.pending_prefixes.should_wait(request.request_id, request.prompt_token_ids,
                                                      num_computed_tokens, hit[1], perf_counter_ns(),
                                                      lambda donor: self._matching_attention(donor, hit))):
            return None, False
        request._superload_match = (*hit, num_computed_tokens)
        return count, True

    def _snapshot(self, request_id, key, groups, length, first_page=None, cached_tokens=0):
        blocks = select_blocks(groups, self.states, (length + self.block_size - 1) // self.block_size,
                               self._kv_cache_config.num_blocks)
        return Snapshot(request_id, key, blocks, length, first_page, cached_tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if self.pending_prefixes is not None:
            self.pending_prefixes.discard(request.request_id)
        match = getattr(request, "_superload_match", None)
        request._superload_match = None
        if num_external_tokens:
            if match is None or match[1] - match[2] != num_external_tokens:
                raise RuntimeError("invalid hybrid snapshot allocation")
            key, length, cached_tokens = match
            first_page = self.index.entries[key].first_page if self.dynamic else None
            transfer = self._snapshot(request.request_id, key, blocks.get_block_ids(), length,
                                      first_page, cached_tokens)
            if self.dynamic and self.index.pool:
                self.index.pool.pin(request.request_id, key)
            self.pending.append(transfer)
            if self.pending_prefixes is not None and not request.skip_reading_prefix_cache:
                self.pending_prefixes.record(transfer)
            # Async reloads re-enter scheduling with zero *new* external tokens.
            # A lookup or a quote alone does not mean the request actually read.
            if self.prefill_policy == "by_source":
                request._superload_restore_epoch = request.num_preemptions
        elif self.dynamic and self.dynamic.may_write(request, self.index):
            # NewRequestData does not carry cache_salt. Allow only IDs vetted here.
            self.write_candidates[request.request_id] = request
        if self.budget:
            if num_external_tokens:
                self.budget.reserve(request.request_id, num_external_tokens)
            quote = getattr(request, "_superload_estimate", None)
            request._superload_estimate = None
            if quote is not None and self.decisions:
                self.decisions.write(json.dumps(dict(
                    request_id=request.request_id, allocated_tokens=num_external_tokens,
                    **asdict(quote))) + "\n")

    def build_connector_meta(self, scheduler_output):
        if self.pending_prefixes is not None:
            # vLLM publishes a producer's prefix only after both workers finish.
            for req in scheduler_output.scheduled_new_reqs:
                self.pending_prefixes.discard(req.req_id)
            for request_id in (*scheduler_output.scheduled_cached_reqs.req_ids,
                               *scheduler_output.finished_req_ids):
                self.pending_prefixes.discard(request_id)
        if self.mode == "seed":
            for req in scheduler_output.scheduled_new_reqs:
                tokens = req.prompt_token_ids or []
                length = len(tokens)
                if (not length or length % self.block_size or req.num_computed_tokens
                        or req.mm_features or req.lora_request or req.prompt_embeds is not None
                        or scheduler_output.num_scheduled_tokens[req.req_id] != length):
                    raise ValueError("seed one fresh, block-aligned text prefix in a single prefill")
                self.pending.append(self._snapshot(req.req_id, prefix_key(tokens, length),
                                                   req.block_ids, length))
        saves = []
        if self.dynamic:
            # Decide once per step, never independently on each worker. When a
            # previous batch is outstanding, skip admission without blocking.
            busy = self.dynamic.async_pages and self.index.pending
            for req in (() if busy else scheduler_output.scheduled_new_reqs):
                request = self.write_candidates.get(req.req_id)
                # An earlier reservation in this batch can cross the threshold.
                if request is None or not self.dynamic.may_write(request, self.index):
                    continue
                end = req.num_computed_tokens + scheduler_output.num_scheduled_tokens[req.req_id]
                entry = self.index.reserve(request.prompt_token_ids, end)
                if entry:
                    saves.append(self._snapshot(req.req_id, entry.key, req.block_ids, end, entry.first_page))
            self.write_candidates.clear()
        transfers, self.pending = self.pending, []
        if isinstance(self.budget, QueuedReloadBudget):
            self.budget.dispatch(t.request_id for t in transfers)
        return HybridMetadata(transfers, saves)

    def build_connector_worker_meta(self):
        if self.writer:
            completed = self.writer.poll()
            if completed:
                for _, event in completed:
                    if self.stats:
                        self.stats.write(json.dumps(dict(event, rank=self.rank)) + "\n")
                self.ack = WriteAck((self.rank,), tuple(entry for entry, _ in completed))
        result, self.ack = self.ack, None
        if getattr(self, "service_samples", None):
            if result is None:
                result = WriteAck((), ())
            result.samples = tuple(self.service_samples)
            self.service_samples.clear()
        return result

    def update_connector_output(self, connector_output):
        if self.dynamic and getattr(self.index, "pool", None):
            self.index.pool.complete(getattr(connector_output, "finished_recving", None))
            self.index.poll_reclaim()
        ack = getattr(connector_output, "kv_connector_worker_meta", None)
        if self.budget:
            if ack and (feedback := getattr(self.budget.costs, "feedback", None)):
                feedback.collect(ack.samples)
            self.budget.complete(connector_output.finished_recving)
        if self.dynamic and ack and ack.entries:
            if self.dynamic.async_pages:
                self.index.acknowledge(ack.ranks, ack.entries)
            else:
                self.index.publish(ack.ranks, ack.entries)

    def _extent(self, transfer):
        if not self.dynamic:
            return self.store.entries[transfer.key]
        return Entry(transfer.key, transfer.tokens, transfer.first_page)

    def _spans(self, transfer):
        for group, plane, size in self.planes:
            for i, block in enumerate(transfer.blocks[group]):
                if not 0 < block < self._kv_cache_config.num_blocks:
                    raise ValueError("invalid hybrid destination")
                length = size
                if self.dynamic and not self.states[group]:
                    rows = min(self.block_size, transfer.tokens - i * self.block_size)
                    if rows <= 0 or rows % 128 or size % self.block_size:
                        raise ValueError("invalid number of attention rows")
                    length = size // self.block_size * rows
                resident = not self.states[group] and i * self.block_size < transfer.cached_tokens
                yield None if resident else plane.data_ptr() + block * size, length

    def start_load_kv(self, forward_context, **kwargs):
        if self.mode == "seed":
            return
        transfers = self._get_connector_metadata().transfers
        if not transfers:
            return
        deadline = self.window.admit(perf_counter_ns())
        if self.reload_order:
            transfers = self.reload_order.arrange(transfers)
        for transfer in transfers:
            extent = self._extent(transfer)
            spans = list(self._spans(transfer))
            full_size = sum(n for _, n in spans)
            if self.dynamic and full_size != payload_bytes(transfer.tokens):
                raise ValueError("incorrect dynamic payload size")
            padding = extent.blocks * PAGE - full_size
            if not 0 <= padding < PAGE:
                raise ValueError("incorrect hybrid snapshot size")
            pages = reload_pages(extent.first_page, spans, padding)
            # A partially needed page may also contain bytes that belong to a
            # shared HBM block. Write those bytes only to request-private scratch.
            scratch = torch.empty(sum(n for _, page in pages for address, n in page if address is None),
                                  dtype=torch.uint8, device=self.device)
            cursor = scratch.data_ptr()
            offsets = (offset for offset, _ in pages)
            if self.span_upload and not transfer.cached_tokens:
                if padding:
                    spans.append((cursor, padding))
                future = self.scheduler.submit_spans(offsets, spans)
            else:
                destinations = []
                for _, page in pages:
                    destination = []
                    for address, length in page:
                        if address is None:
                            address = cursor
                            cursor += length
                        destination.append((address, length))
                    destinations.append(destination)
                future = self.scheduler.submit_scattered(offsets, destinations)
            self.active[transfer.request_id] = future, scratch, pages, transfer, deadline

    def wait_for_save(self):
        if self.dynamic:
            saves = self._get_connector_metadata().saves
            if saves:
                torch.npu.synchronize(self.device)
                if self.writer:
                    self.writer.stage(
                        [(self._extent(t), t) for t in saves],
                        lambda t: (self.acl.download(address, size) for address, size in self._spans(t)))
                    return
                for transfer in saves:
                    start = perf_counter_ns()
                    entry = self._extent(transfer)
                    self.store.write(entry, (self.acl.download(address, size)
                                              for address, size in self._spans(transfer)))
                    if self.stats:
                        self.stats.write(json.dumps(dict(
                            event="write", request_id=transfer.request_id, rank=self.rank,
                            snapshot_page=entry.first_page,
                            tokens=entry.tokens, bytes=entry.blocks * PAGE,
                            payload_bytes=payload_bytes(entry.tokens),
                            write_ms=(perf_counter_ns() - start) / 1e6)) + "\n")
                self.ack = WriteAck((self.rank,), tuple(self._extent(t) for t in saves))
            return
        if self.mode != "seed":
            return
        transfers = self._get_connector_metadata().transfers
        if transfers:
            torch.npu.synchronize(self.device)
        for transfer in transfers:
            spans = list(self._spans(transfer))
            size = sum(n for _, n in spans)

            def payload():
                for address, length in spans:
                    yield self.acl.download(address, length)
                yield bytes(-size % PAGE)

            self.store.append(transfer.key, pages_for(size), payload())

    def get_finished(self, finished_req_ids):
        if not self.active:
            return None, None
        now = perf_counter_ns()
        ready = self.window.ready(((key, deadline, future.done())
                                   for key, (future, _, _, _, deadline) in self.active.items()), now)
        for request_id, group_size in ready.items():
            future, scratch, pages, transfer, _ = self.active[request_id]
            # vLLM 0.23's invalid-block recovery assumes a single group.
            # Propagate faults instead of treating a partial TP load as a hit.
            result = future.result()
            if result.bytes_copied != len(pages) * PAGE:
                raise RuntimeError("incomplete hybrid TP reload")
            verified = self.options.get("verify_load", False)
            if verified:
                # Diagnostic only. D2H and a second file read perturb latency.
                with self.store.file.open("rb") as source:
                    for offset, page in pages:
                        source.seek(offset * PAGE)
                        data = source.read(PAGE)
                        position = 0
                        for address, length in page:
                            expected = data[position:position + length]
                            if address is not None and self.acl.download(address, length) != expected:
                                raise RuntimeError("hybrid KV readback mismatch")
                            position += length
            if self.policy == "superload":
                note_runtime_effective()
            if (getattr(self, "service_samples", None) is not None and not verified
                    and not transfer.cached_tokens and not result.cached_pages):
                self.service_samples.append((request_id, self.rank, transfer.tokens, result.ready_ms))
            if self.stats:
                self.stats.write(json.dumps(dict(request_id=request_id, rank=self.rank,
                                                 bytes=result.bytes_copied,
                                                 payload_bytes=result.bytes_copied - scratch.numel(),
                                                 event="read", tokens=transfer.tokens,
                                                 **({"snapshot_page": transfer.first_page}
                                                    if self.dynamic else {}),
                                                 cached_prefix_tokens=transfer.cached_tokens,
                                                 release_group_size=group_size,
                                                 release_ms=(now - result.submitted_ns) / 1_000_000,
                                                 storage_bytes=result.storage_bytes,
                                                 cached_pages=result.cached_pages,
                                                 verified=verified, ready_ms=result.ready_ms)) + "\n")
            del self.active[request_id]
        return None, set(ready) or None

    def request_finished_all_groups(self, request, block_ids):
        if self.pending_prefixes is not None:
            self.pending_prefixes.discard(request.request_id)
        return False, None

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def shutdown(self):
        try:
            if self.writer:
                self.writer.close()
        finally:
            self._close_resources()

    def _close_resources(self):
        if self.scheduler:
            self.scheduler.close()
        if self.stats:
            self.stats.close()
        if self.decisions:
            self.decisions.close()
        if self.dynamic:
            for name in ("index", "store"):
                if obj := getattr(self, name, None):
                    obj.close()
