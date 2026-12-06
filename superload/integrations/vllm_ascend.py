"""SuperLoad's vLLM V1 connector for single-device Ascend attention KV."""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch_npu
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)

from .. import Ascend, Geometry, ReloadScheduler
from .prefix_store import PrefixStore, prefix_key


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Transfer:
    request_id: str
    block_ids: tuple[int, ...]
    first_page: int = 0
    key: str = ""


@dataclass
class Metadata(KVConnectorMetadata):
    transfers: list[Transfer] = field(default_factory=list)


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
        self._store = None
        self._to_load = {}
        self._active = {}
        self._load_errors = set()
        self._scheduler = None
        self._stats = None
        if role == KVConnectorRole.SCHEDULER and self._mode == "load":
            self._store = self._open_store()

    def _open_store(self, create=False):
        return PrefixStore(self._options["path"], model=self._model, block_size=self._block_size, create=create)

    def register_kv_caches(self, kv_caches):
        if not kv_caches:
            raise ValueError("SuperLoad expects registered KV caches")
        self._planes = []
        layout = []
        for name, pair in sorted(kv_caches.items()):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("SuperLoad expects separate K/V tensor planes")
            for plane in pair:
                if (plane.device.type != "npu" or not plane.is_contiguous() or plane.ndim < 2
                        or plane.shape[1] != self._block_size or torch_npu.get_npu_format(plane) != 2
                        or plane.shape[0] < self._kv_cache_config.num_blocks):
                    raise ValueError("SuperLoad expects dense NPU tensors indexed by vLLM block")
                page_bytes = plane.stride(0) * plane.element_size()
                self._planes.append((plane, page_bytes))
                layout.append([name, list(plane.shape[1:]), str(plane.dtype), page_bytes])
        self._store = self._open_store(create=self._mode == "seed")
        total_bytes = sum(page_bytes for _, page_bytes in self._planes)
        if self._store.layout and self._store.layout != layout:
            raise ValueError("prefix store does not match the worker KV layout")
        self._store.layout = layout
        self._store.page_bytes = total_bytes
        if self._mode == "load":
            device = Ascend(self._planes[0][0].device.index)
            geometry = Geometry(layers=1, heads=1, head_dim=1, tokens=total_bytes // 2, dtype_bytes=1)
            self._scheduler = ReloadScheduler(
                self._store.file, geometry=geometry, device=device,
                policy=self._options.get("policy", "superload"), io=self._options.get("io", "direct"),
                chunk_pages=self._options.get("chunk_pages", 2),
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
            )
            self._scheduler.__enter__()
            if self._options.get("stats_path"):
                self._stats = Path(self._options["stats_path"]).open("a", encoding="utf-8", buffering=1)
        LOGGER.info("SuperLoad %s: %d bytes per KV block", self._mode, total_bytes)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if (self._mode == "seed" or not request.prompt_token_ids or request.mm_features
                or request.lora_request or request.cache_salt is not None):
            return 0, False
        extent = self._store.match(request.prompt_token_ids, num_computed_tokens)
        if extent is None:
            return 0, False
        return extent.blocks * self._block_size - num_computed_tokens, True

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens:
            count = num_external_tokens // self._block_size
            extent = self._store.match(request.prompt_token_ids)
            offset = extent.blocks - count
            destinations = tuple(blocks.get_block_ids()[0][offset:extent.blocks])
            if len(destinations) != count:
                raise RuntimeError("vLLM did not allocate all destination blocks")
            self._to_load[request.request_id] = Transfer(request.request_id, destinations, extent.first_page + offset)

    def build_connector_meta(self, scheduler_output):
        if self._mode == "load":
            metadata = Metadata(list(self._to_load.values()))
            self._to_load.clear()
            return metadata
        transfers = []
        for request in scheduler_output.scheduled_new_reqs:
            tokens = request.prompt_token_ids or []
            count = (len(tokens) - 1) // self._block_size
            if count <= 0:
                continue
            if request.num_computed_tokens or scheduler_output.num_scheduled_tokens[request.req_id] < count * self._block_size:
                raise RuntimeError("seed each prefix in one fresh prefill with a sufficient token budget")
            transfers.append(Transfer(request.req_id, tuple(request.block_ids[0][:count]),
                                      key=prefix_key(tokens, count * self._block_size)))
        return Metadata(transfers)

    def start_load_kv(self, forward_context, **kwargs):
        if self._mode == "seed":
            return
        for transfer in self._get_connector_metadata().transfers:
            destinations = tuple(tuple((plane.data_ptr() + block * size, size) for plane, size in self._planes)
                                 for block in transfer.block_ids)
            try:
                future = self._scheduler.submit_scattered(
                    range(transfer.first_page, transfer.first_page + len(destinations)), destinations)
            except (BufferError, ValueError) as error:
                LOGGER.error("SuperLoad could not admit %s: %s", transfer.request_id, error)
                self._active[transfer.request_id] = (None, transfer)
            else:
                self._active[transfer.request_id] = (future, transfer)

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
            self._store.append(transfer.key, blocks, self._device_bytes(transfer))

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
        with self._store.file.open("rb") as stored:
            stored.seek(transfer.first_page * self._store.page_bytes)
            for actual in self._device_bytes(transfer):
                if actual != stored.read(len(actual)):
                    raise ValueError(f"device KV differs from seeded file for {transfer.request_id}")

    def get_finished(self, finished_req_ids):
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
                prefix = self._options.get("verify_id_prefix")
                if result is not None and prefix and request_id.startswith(prefix):
                    self._verify_device_bytes(transfer)
                    event["verified_device_bytes"] = result.bytes_copied
                self._stats.write(json.dumps(event) + "\n")
            ready.add(request_id)
            del self._active[request_id]
        return None, ready or None

    def get_block_ids_with_load_errors(self):
        errors, self._load_errors = self._load_errors, set()
        return errors

    def shutdown(self):
        if self._scheduler is not None:
            self._scheduler.close()
        if self._stats is not None:
            self._stats.close()
