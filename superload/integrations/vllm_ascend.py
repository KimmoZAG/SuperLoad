"""SuperLoad's vLLM V1 connector for single-device Ascend attention KV."""

import json
import logging
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import torch
import torch_npu
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)

from .. import Ascend, Geometry, ReloadScheduler
from .bidaw import BidawDevice, BidawHost, PreparedKV, SaveKV
from .completion import CompletionMailbox
from .nz_stripes import NATIVE_LAYOUT, NZPrefixKey
from .prefix_store import PrefixStore, page_keys, prefix_key


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Transfer:
    request_id: str
    block_ids: tuple[int, ...]
    first_page: int = 0
    key: str = ""
    prepared: PreparedKV | None = None
    seed_keys: tuple[bytes, ...] = ()
    nz_prefix_keys: tuple[NZPrefixKey, ...] = ()
    completion_generation: int = 0


@dataclass
class Metadata(KVConnectorMetadata):
    transfers: list[Transfer] = field(default_factory=list)
    saves: list[SaveKV] = field(default_factory=list)


class SuperLoadConnector(KVConnectorBase_V1):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        parallel = vllm_config.parallel_config
        if parallel.world_size != 1 or len(kv_cache_config.kv_cache_groups) != 1:
            raise ValueError("SuperLoad requires single-device, single-group attention KV")
        if vllm_config.speculative_config is not None:
            raise ValueError("SuperLoad requires standard decoding")
        self._options = self._kv_transfer_config.kv_connector_extra_config
        self._mode = self._options.get("mode", "load")
        if self._mode not in ("seed", "load"):
            raise ValueError("SuperLoad expects seed or load mode")
        self._block_size = vllm_config.cache_config.block_size
        model = vllm_config.model_config
        self._model = f"{model.model}:{model.revision}:{model.dtype}:{vllm_config.cache_config.cache_dtype}"
        self._mla_nz = bool((getattr(vllm_config, "additional_config", None) or {}).get("enable_kv_nz"))
        self._store = None
        self._to_load = {}
        self._active = {}
        self._load_errors = set()
        self._scheduler = None
        self._stats = None
        mailbox_name = self._options.get("early_completion")
        self._completion = (CompletionMailbox(mailbox_name, receiver=role == KVConnectorRole.SCHEDULER)
                            if mailbox_name else None)
        self._completion_pending = {}
        self._completion_generation = 0
        self._early_trace = None
        if mailbox_name and role == KVConnectorRole.SCHEDULER and self._options.get("trace_reload"):
            path = Path(f"{self._options['stats_path']}.early-loads.jsonl")
            self._early_trace = path.open("a", encoding="utf-8", buffering=1)
        self._bidaw = self._mode == "load" and self._options.get("policy") == "bidaw"
        self._bidaw_host = None
        self._bidaw_device = None
        self._bidaw_failed = set()
        self._bidaw_snapshots = {}
        self._bidaw_writeback = self._bidaw and self._options.get("bidaw_writeback", False)
        self._bidaw_prefix_lookup = None
        self._to_save = []
        self._saving = {}
        if self._bidaw_writeback:
            from vllm.v1.kv_cache_interface import FullAttentionSpec

            group = kv_cache_config.kv_cache_groups[0]
            spec = group.kv_cache_spec
            if (not isinstance(spec, FullAttentionSpec) or spec.sliding_window is not None
                    or spec.attention_chunk_size is not None or spec.block_size != self._block_size):
                raise ValueError("Bidaw writeback requires uniform full-attention KV blocks")
            self._live_page_bytes = spec.page_size_bytes * len(group.layer_names)
        if role == KVConnectorRole.SCHEDULER and self._mode == "load":
            if not self._bidaw_writeback:
                self._store = self._open_store()
            if self._bidaw:
                self._bidaw_host = BidawHost(
                    self._live_page_bytes if self._bidaw_writeback else self._store.page_bytes,
                    self._options.get("bidaw_cache_pages", 32), self._options.get("buffer_pages", 84),
                    self._options.get("io", "direct"),
                    live_root=self._options["path"] if self._bidaw_writeback else None,
                    read_workers=self._options.get("read_workers", 1))

    def _open_store(self, create=False):
        return PrefixStore(self._options["path"], model=self._model, block_size=self._block_size, create=create,
                           indexed=self._options.get("indexed_prefixes", False))

    def _inspect_kv_cache_layout(self, kv_caches):
        if not kv_caches:
            raise ValueError("SuperLoad expects registered KV caches")
        self._planes = []
        layout = []
        gqa_nz = self._options.get("qwen3_gqa_nz", False)
        if gqa_nz:
            spec = self._kv_cache_config.kv_cache_groups[0].kv_cache_spec
            packed_shape = (spec.num_kv_heads * spec.head_size // 16, 128, 16)
        for name, pair in sorted(kv_caches.items()):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("SuperLoad expects separate K/V tensor planes")
            for plane in pair:
                if (plane.device.type != "npu" or not plane.is_contiguous() or plane.ndim < 2
                        or plane.shape[0] < self._kv_cache_config.num_blocks):
                    raise ValueError("SuperLoad expects dense NPU tensors indexed by vLLM block")
                tensor_format = torch_npu.get_npu_format(plane)
                if gqa_nz:
                    if (tuple(plane.shape[1:]) != packed_shape or self._block_size != 128
                            or plane.dtype != torch.bfloat16 or tensor_format != 0):
                        raise ValueError(f"Unexpected Qwen3 NZ page geometry for {name}")
                elif plane.shape[1] != self._block_size or tensor_format != 2:
                    raise ValueError("SuperLoad expects dense NPU tensors indexed by vLLM block")
                page_bytes = plane.stride(0) * plane.element_size()
                self._planes.append((plane, page_bytes))
                entry = [name, list(plane.shape[1:]), str(plane.dtype), page_bytes]
                if gqa_nz:
                    entry.append("gqa-bf16-nz16")
                elif self._mla_nz:
                    entry.append(NATIVE_LAYOUT)
                layout.append(entry)
        return layout

    def register_kv_caches(self, kv_caches):
        layout = self._inspect_kv_cache_layout(kv_caches)
        total_bytes = sum(page_bytes for _, page_bytes in self._planes)
        if self._bidaw_writeback:
            if self._live_page_bytes != total_bytes:
                raise ValueError("Bidaw writeback does not match the worker KV layout")
        else:
            self._store = self._open_store(create=self._mode == "seed")
            if self._store.layout and self._store.layout != layout:
                raise ValueError("prefix store does not match the worker KV layout")
            self._store.layout = layout
            self._store.page_bytes = total_bytes
        if self._mode == "load":
            device = Ascend(self._planes[0][0].device.index)
            if self._options.get("stats_path"):
                self._stats = Path(self._options["stats_path"]).open("a", encoding="utf-8", buffering=1)
            if self._bidaw:
                self._bidaw_device = BidawDevice(device, total_bytes)
                return
            geometry = Geometry(layers=1, heads=1, head_dim=1, tokens=total_bytes // 2, dtype_bytes=1)
            self._scheduler = ReloadScheduler(
                self._store.file, geometry=geometry, device=device,
                policy=self._options.get("policy", "superload"), io=self._options.get("io", "direct"),
                chunk_pages=self._options.get("chunk_pages", 2),
                read_workers=self._options.get("read_workers", 1),
                host_cache_pages=self._options.get("host_cache_pages", 0),
                min_chunk_pages=self._options.get("min_chunk_pages"),
                first_chunk_pages=self._options.get("first_chunk_pages"),
                tail_chunk_pages=self._options.get("tail_chunk_pages"),
                short_chunk_pages=self._options.get("short_chunk_pages"),
                buffer_pages=self._options.get("buffer_pages"),
                buffer_count=self._options.get("buffer_count", 3),
                short_pages=self._options.get("short_pages", 4),
                max_requests=self._options.get("max_requests", 128),
                cached_pages=self._options.get("cached_pages", ()),
                parity_pairs=self._options.get("parity_pairs", ()),
                anchor_ttl_ms=self._options.get("anchor_ttl_ms", 50),
                parity_xor=self._options.get("parity_xor", "python"),
                parity_reuse_staging=self._options.get("parity_reuse_staging", False),
                parity_keep_for_pending=self._options.get("parity_keep_for_pending", False),
                device_scatter_library=self._options.get("device_scatter_library"),
                device_scatter_pages=self._options.get("device_scatter_pages", 4),
                device_scatter_async=self._options.get("device_scatter_async", False),
                register_staging=self._options.get("register_staging", False),
                stripe_path=self._options.get("stripe_path"),
                stripe_bytes=self._options.get("stripe_bytes", 0),
                byte_staging=self._options.get("byte_staging", False),
                nz_page=self._options.get("nz_page"),
                share_reads=self._options.get("share_reads", False),
                share_h2d=self._options.get("share_h2d", False),
            )
            self._scheduler.__enter__()
        LOGGER.info("SuperLoad %s: %d bytes per KV block", self._mode, total_bytes)

    def get_num_new_matched_tokens(self, request, num_computed_tokens, *, at_arrival=False):
        if (self._mode == "seed" or not request.prompt_token_ids or request.mm_features
                or request.lora_request or request.cache_salt is not None):
            return 0, False
        if self._bidaw:
            if getattr(request, "prompt_embeds", None) is not None or getattr(request, "resumable", False):
                return 0, False
            return self._bidaw_match(request, num_computed_tokens, at_arrival=at_arrival)
        extent = self._match_snapshot(request, num_computed_tokens)
        if extent is None:
            return 0, False
        return extent.blocks * self._block_size - num_computed_tokens, True

    def _match_snapshot(self, request, num_computed_tokens=0):
        return self._store.match(request.prompt_token_ids, num_computed_tokens)

    def bind_bidaw_prefix_lookup(self, lookup):
        if self._bidaw_host is None:
            raise ValueError("Bidaw arrival prefetch requires the Bidaw host tier")
        self._bidaw_prefix_lookup = lookup

    def on_new_request(self, request):
        if self._bidaw_host is None:
            return
        lookup = self._bidaw_prefix_lookup
        computed = 0
        if self._vllm_config.cache_config.enable_prefix_caching:
            if lookup is None:
                return
            computed = lookup(request)
        self.get_num_new_matched_tokens(request, computed, at_arrival=lookup is not None)
        if lookup is not None:
            self._bidaw_host.dispatch()

    @staticmethod
    def _bidaw_session(request):
        sampling = request.sampling_params
        extra = (sampling.extra_args or {}) if sampling is not None else {}
        session = extra.get("bidaw_session_id")
        return session if isinstance(session, str) and session else None

    def _bidaw_match(self, request, computed, *, at_arrival=False):
        host = self._bidaw_host
        request_id = request.request_id
        if request_id in self._bidaw_failed:
            return 0, False
        if computed % self._block_size:
            return 0, False
        host.poll()
        start = computed // self._block_size
        tokens = request.prompt_token_ids
        session = self._bidaw_session(request)
        job = host.get(request_id)
        if job is not None and start != job.block_start:
            # A vLLM device prefix may grow while the SSD read is pending.
            host.release(request_id, retain=False)
            if host.get(request_id) is not None:
                return None, False
            job = None
        if job is None:
            if self._bidaw_writeback:
                if session is None:
                    return 0, False
                if host.saving(session):
                    return None, False
                path, available = host.version(session)
                count = min(len(available), (len(tokens) - 1) // self._block_size)
                keys = page_keys(tokens, self._block_size, count)
                # Prefix hashes include all preceding tokens, so the first mismatch ends the match.
                count = next((i for i, (stored, wanted) in enumerate(zip(available, keys))
                              if stored != wanted), count)
                first = start
                keys = keys[start:count]
            else:
                if request_id not in self._bidaw_snapshots:
                    self._bidaw_snapshots[request_id] = self._store.match(tokens)
                extent = self._bidaw_snapshots[request_id]
                if extent is None or extent.blocks <= start:
                    return 0, False
                path, first = self._store.file, extent.first_page + start
                keys = page_keys(tokens, self._block_size, extent.blocks - start, start)
            if not keys:
                return 0, False
            try:
                job = host.prepare(request_id, session or request_id, request.arrival_time,
                                   path, first, keys, block_start=start)
            except ValueError as error:
                if at_arrival:
                    # The authoritative device hit may have grown before admission.
                    return 0, False
                LOGGER.warning("Bidaw falls back to prefill for %s: %s", request_id, error)
                self._bidaw_failed.add(request_id)
                return 0, False
        if job.error is not None:
            LOGGER.warning("Bidaw SSD read failed for %s: %s", request_id, job.error)
            host.release(request_id, retain=False)
            self._bidaw_failed.add(request_id)
            return 0, False
        if not job.ready_ns:
            return None, False
        return len(job.keys) * self._block_size, True

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens:
            count = num_external_tokens // self._block_size
            if self._bidaw:
                job = self._bidaw_host.get(request.request_id)
                # vLLM may already hold the first device blocks of the prefix.
                offset = job.block_start
                destinations = tuple(blocks.get_block_ids()[0][offset:offset + count])
                if len(destinations) != count or len(job.keys) != count:
                    raise RuntimeError("vLLM did not allocate all Bidaw destination blocks")
                self._to_load[request.request_id] = Transfer(
                    request.request_id, destinations, job.first_page, prepared=self._bidaw_host.transfer(job))
                return
            extent = self._match_snapshot(request)
            offset = extent.blocks - count
            destinations = tuple(blocks.get_block_ids()[0][offset:extent.blocks])
            if len(destinations) != count:
                raise RuntimeError("vLLM did not allocate all destination blocks")
            generation = 0
            verify = self._options.get("verify_id_prefix")
            if self._completion is not None and not (verify and request.request_id.startswith(verify)):
                self._completion_generation += 1
                generation = self._completion_generation
                self._completion_pending[request.request_id] = generation
            self._to_load[request.request_id] = Transfer(request.request_id, destinations, extent.first_page + offset,
                                                         completion_generation=generation)

    def take_early_completions(self):
        if self._completion is None or not self._completion_pending:
            return ()
        return tuple(self._completion.ready(self._completion_pending))

    def trace_early_completions(self, requests):
        if self._early_trace is not None:
            observed = perf_counter_ns()
            for request_id in requests:
                self._early_trace.write(json.dumps({"request_id": request_id, "early_report_ns": observed}) + "\n")

    def _publish_completion(self, transfer, future):
        if not future.cancelled() and future.exception() is None:
            self._completion.publish(transfer.request_id, transfer.completion_generation)

    def build_connector_meta(self, scheduler_output):
        if self._mode == "load":
            if self._bidaw:
                self._bidaw_host.poll()
                self._bidaw_host.dispatch()
            metadata = Metadata(list(self._to_load.values()), self._to_save)
            self._to_load.clear()
            self._to_save = []
            return metadata
        transfers = []
        reference = self._options.get("seed_reference_id_prefix")
        for request in scheduler_output.scheduled_new_reqs:
            if reference and request.req_id.startswith(reference):
                continue
            tokens = request.prompt_token_ids or []
            count = (len(tokens) - 1) // self._block_size
            if count <= 0:
                continue
            if request.num_computed_tokens or scheduler_output.num_scheduled_tokens[request.req_id] < count * self._block_size:
                raise RuntimeError("seed each prefix in one fresh prefill with a sufficient token budget")
            transfers.append(Transfer(request.req_id, tuple(request.block_ids[0][:count]),
                                      key=prefix_key(tokens, count * self._block_size),
                                      seed_keys=(page_keys(tokens, self._block_size, count)
                                                 if self._options.get("indexed_prefixes") else ())))
        return Metadata(transfers)

    def start_load_kv(self, forward_context, **kwargs):
        if self._mode == "seed":
            return
        metadata = self._get_connector_metadata()
        for save in metadata.saves:
            self._saving[save.request_id] = self._bidaw_device.save(save, self._device_spans(save.block_ids))
        for transfer in metadata.transfers:
            destinations = self._device_spans(transfer.block_ids)
            try:
                if transfer.prepared is not None:
                    future = self._bidaw_device.submit(transfer.prepared, destinations)
                else:
                    future = self._submit_transfer(transfer, destinations)
            except (BufferError, ValueError) as error:
                LOGGER.error("SuperLoad could not admit %s: %s", transfer.request_id, error)
                self._active[transfer.request_id] = (None, transfer)
            else:
                self._active[transfer.request_id] = (future, transfer)
                if transfer.completion_generation:
                    future.add_done_callback(partial(self._publish_completion, transfer))

    def _submit_transfer(self, transfer, destinations):
        return self._scheduler.submit_scattered(
            range(transfer.first_page, transfer.first_page + len(destinations)), destinations)

    def _transfer_trace(self, transfer):
        return {}

    def _device_spans(self, blocks):
        return tuple(tuple((plane.data_ptr() + block * size, size) for plane, size in self._planes)
                     for block in blocks)

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        if self._mode != "seed":
            return
        for transfer in self._get_connector_metadata().transfers:
            if transfer.key in self._store.entries:
                continue
            blocks = len(transfer.block_ids)
            if blocks == 0:
                raise RuntimeError("missing allocated KV blocks in seed")
            self._store.append(transfer.key, blocks, self._device_bytes(transfer), keys=transfer.seed_keys)

    def _device_bytes(self, transfer):
        blocks = len(transfer.block_ids)
        indexes = torch.tensor(transfer.block_ids, device=self._planes[0][0].device, dtype=torch.long)
        with torch.inference_mode():
            planes = [plane.index_select(0, indexes).cpu().contiguous().view(torch.uint8).numpy().reshape(blocks, size)
                      for plane, size in self._planes]
        for block in range(blocks):
            for plane in planes:
                yield memoryview(plane[block])

    def _verify_device_bytes(self, transfer):
        if transfer.prepared is not None:
            self._bidaw_device.verify(transfer.prepared, self._device_bytes(transfer),
                                      tuple(size for _, size in self._planes))
            return
        with self._store.file.open("rb") as stored:
            stored.seek(transfer.first_page * self._store.page_bytes)
            for actual in self._device_bytes(transfer):
                if actual != stored.read(len(actual)):
                    raise ValueError(f"device KV differs from seeded file for {transfer.request_id}")

    def get_finished(self, finished_req_ids):
        saved = set()
        for request_id, future in tuple(self._saving.items()):
            if future.done():
                try:
                    future.result()
                except Exception:
                    LOGGER.exception("Bidaw failed to save %s", request_id)
                saved.add(request_id)
                del self._saving[request_id]
        ready = set()
        for request_id, (future, transfer) in tuple(self._active.items()):
            blocks = transfer.block_ids
            if future is not None and not future.done():
                continue
            result = None
            try:
                if future is not None:
                    result = future.result()
            except Exception:
                LOGGER.exception("SuperLoad failed to load %s", request_id)
            if result is None:
                self._load_errors.update(blocks)
            if self._stats is not None:
                event = {"request_id": request_id, "blocks": len(blocks),
                         "bytes": result.bytes_copied if result else 0,
                         "ready_ms": result.ready_ms if result else None}
                if result is not None:
                    event.update(storage_bytes=result.storage_bytes, cached_pages=result.cached_pages,
                                 recovered_pages=result.recovered_pages, host_cache_ns=result.host_cache_ns,
                                 read_calls=result.read_calls, disk_ns=result.disk_ns, upload_ns=result.upload_ns)
                    if self._options.get("trace_reload"):
                        event.update(reload_submitted_ns=result.submitted_ns, hbm_ready_ns=result.ready_ns,
                                     worker_report_ns=perf_counter_ns())
                    if self._options.get("byte_staging"):
                        event.update(staging_payload_bytes=result.staging_payload_bytes,
                                     staging_peak_bytes=result.staging_peak_bytes)
                    if transfer.prepared is not None:
                        prepared = transfer.prepared
                        event["host_ready_ms"] = (prepared.ready_ns - prepared.submitted_ns) / 1e6
                if result is not None and result.shared_prefix_bytes:
                    event["shared_prefix_bytes"] = result.shared_prefix_bytes
                if result is not None and (result.shared_read_pages or result.shared_upload_bytes):
                    event.update(shared_read_pages=result.shared_read_pages,
                                 shared_upload_bytes=result.shared_upload_bytes)
                if result is not None and result.host_suffix_bytes:
                    event["host_suffix_bytes"] = result.host_suffix_bytes
                if self._options.get("trace_reload") or transfer.nz_prefix_keys:
                    event.update(self._transfer_trace(transfer))
                prefix = self._options.get("verify_id_prefix")
                if result is not None and prefix and request_id.startswith(prefix):
                    self._verify_device_bytes(transfer)
                    event["verified_device_bytes"] = (len(blocks) * self._store.page_bytes
                                                      if self._store else result.bytes_copied)
                self._stats.write(json.dumps(event) + "\n")
            ready.add(request_id)
            del self._active[request_id]
        return saved or None, ready or None

    def update_connector_output(self, connector_output):
        if self._completion is not None:
            for request_id in connector_output.finished_recving or ():
                self._completion_pending.pop(request_id, None)
        if self._bidaw_host is not None:
            for request_id in connector_output.finished_recving or ():
                self._bidaw_host.release(request_id)
            for request_id in connector_output.finished_sending or ():
                self._bidaw_host.finish_save(request_id)

    def request_finished(self, request, block_ids):
        host = self._bidaw_host
        if host is not None:
            self._bidaw_failed.discard(request.request_id)
            self._bidaw_snapshots.pop(request.request_id, None)
            job = host.get(request.request_id)
            if job is not None and not job.sent:
                host.release(request.request_id, retain=False)
            session = self._bidaw_session(request)
            successful = request.status.name in ("FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED")
            if session and request.num_output_tokens and successful:
                host.predictor.answered(session, request.num_output_tokens)
                if (self._bidaw_writeback and request.prompt_token_ids and not request.mm_features
                        and not request.lora_request and request.cache_salt is None
                        and getattr(request, "prompt_embeds", None) is None and not getattr(request, "resumable", False)):
                    count = min(request.num_computed_tokens, request.num_tokens - 1) // self._block_size
                    if count and len(block_ids) >= count:
                        keys = page_keys(request.all_token_ids, self._block_size, count)
                        save = host.begin_save(request.request_id, session, request.arrival_time,
                                               keys, tuple(block_ids[:count]))
                        self._to_save.append(save)
                        return True, None
        return False, None

    def get_block_ids_with_load_errors(self):
        errors, self._load_errors = self._load_errors, set()
        return errors

    def shutdown(self):
        if self._bidaw_device is not None:
            self._bidaw_device.close()
        if self._bidaw_host is not None:
            self._bidaw_host.close()
        if self._scheduler is not None:
            self._scheduler.close()
        if self._stats is not None:
            self._stats.close()
        if self._completion is not None:
            self._completion.close()
        if self._early_trace is not None:
            self._early_trace.close()
