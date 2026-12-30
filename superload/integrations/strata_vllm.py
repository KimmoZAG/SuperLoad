"""Strata's vLLM-Ascend connector for native prefix blocks and layer-wise KV."""

import ctypes as C
import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from time import perf_counter_ns

import torch
from vllm.config import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata, KVConnectorRole
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec

from ..hardware.device import Ascend
from .bidaw import SharedPages
from .prefix_store import page_keys
from .strata_cache import FilePage, HostTransfer, Prefill, StrataHost, TransientPrefixes, form_batch
from .strata_reload import StrataReload
from .strata_store import Backup, StrataStore
from .vllm_ascend import SuperLoadConnector


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Load:
    request_id: str
    blocks: tuple[int, ...]
    host: HostTransfer
    asynchronous: bool


@dataclass
class StrataMetadata(KVConnectorMetadata):
    loads: list[Load]
    saves: list[tuple[bool, Backup]]


class StrataConnector(SuperLoadConnector):
    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config):
        return True

    def __init__(self, config, role, kv_cache_config):
        super().__init__(config, role, kv_cache_config)
        spec = kv_cache_config.kv_cache_groups[0].kv_cache_spec
        if (not isinstance(spec, FullAttentionSpec) or spec.sliding_window is not None
                or spec.attention_chunk_size is not None or spec.block_size != self._block_size):
            raise ValueError("Strata requires uniform full-attention KV blocks")
        self._strata_host = None
        self._strata_storage = None
        self._loader = None
        self._saver = None
        self._planned = {}
        self._bubble_requests = set()
        self._snapshot_pages = dict(self._store.page_index) if self._store is not None else {}
        self._request_keys = {}
        self._request_snapshots = {}
        self._strata_loads = []
        self._strata_saves = []
        self._backups = set()
        self._loading = []
        self._sync_layers = {}
        self._layer_waits = set()
        self._prefetch_policy = self._options.get("strata_prefetch", "best_effort")
        self._prefetch_timeout = self._options.get("strata_prefetch_timeout", 0.1)
        read_pages = self._options.get("buffer_pages", 84)
        self._shared_host_pool = "host_pool_pages" in self._options
        self._host_pages = self._options.get("host_pool_pages", read_pages + self._options.get("strata_cache_pages", 0))
        if self._host_pages < read_pages:
            raise ValueError("Strata host pool must fit the SSD read budget")
        if (self._prefetch_policy not in ("best_effort", "wait_complete", "timeout")
                or not isfinite(self._prefetch_timeout) or self._prefetch_timeout < 0):
            raise ValueError("invalid Strata storage prefetch policy or timeout")
        if role == KVConnectorRole.SCHEDULER:
            self._strata_host = StrataHost(self._store.page_bytes, self._host_pages,
                                           self._options.get("io", "direct"),
                                           read_workers=self._options.get("read_workers", 1),
                                           read_inflight_pages=read_pages)
            try:
                self._strata_storage = StrataStore(
                    Path(self._options["path"]).parent, self._options.get("strata_storage_pages", 512),
                    self._options.get("strata_write_policy", "write_through_selective"),
                    self._options.get("strata_write_threshold", 2),
                    max_pending=self._options.get("buffer_pages", 84))
            except BaseException:
                self._strata_host.close()
                raise

    def register_kv_caches(self, kv_caches):
        layout = self._inspect_kv_cache_layout(kv_caches)
        self._store = self._open_store()
        if self._store.layout != layout:
            raise ValueError("Strata prefix store does not match the worker KV layout")
        self._layer_planes = {}
        offset = 0
        for (name, _, _, size, *layout_tag), (plane, _) in zip(layout, self._planes):
            self._layer_planes.setdefault(name, []).append((plane.data_ptr(), offset, size))
            offset += size
        self._layer_order = sorted(self._layer_planes, key=lambda name: [
            (not term.isdecimal(), int(term) if term.isdecimal() else term)
            for term in re.split(r"(\d+)", name)])
        self._device = Ascend(self._planes[0][0].device.index)
        layer_bytes = max(sum(span[2] for span in planes) for planes in self._layer_planes.values())
        self._loader = StrataReload(
            self._device, self._host_pages * layer_bytes,
            host_mapping=self._options.get("strata_host_mapping", "auto"),
            shared_pool=self._shared_host_pool)
        stream_type = torch.npu.SyncLaunchStream if self._shared_host_pool else torch.npu.Stream
        self._backup_stream = stream_type(device=self._planes[0][0].device)
        self._saver = ThreadPoolExecutor(max_workers=1, thread_name_prefix="strata-backup",
                                           initializer=torch.npu.set_device,
                                           initargs=(self._planes[0][0].device,))
        if self._options.get("stats_path"):
            self._stats = Path(self._options["stats_path"]).open("a", encoding="utf-8", buffering=1)

    @staticmethod
    def supports(request):
        return (bool(request.prompt_token_ids) and not request.mm_features and not request.lora_request
                and request.cache_salt is None and not getattr(request, "skip_reading_prefix_cache", False)
                and getattr(request, "prompt_embeds", None) is None and not getattr(request, "resumable", False))

    def request_keys(self, request, count):
        """Reuse hashes for the immutable prefix of an append-only request."""
        keys = self._request_keys.get(request.request_id, ())
        if len(keys) < count:
            keys = page_keys(request.all_token_ids, self._block_size, count)
            self._request_keys[request.request_id] = keys
        return keys[:count]

    def _prepare(self, request, computed):
        if not self.supports(request) or computed % self._block_size or request.num_computed_tokens:
            return ()
        tokens = request.prompt_token_ids
        start = computed // self._block_size
        count = (len(tokens) - 1) // self._block_size
        if start >= count:
            self._strata_host.cancel(request.request_id)
            return ()
        keys = self.request_keys(request, count)
        if request.request_id not in self._request_snapshots:
            snapshot = self._store.match(tokens)
            if snapshot is not None:
                for index, key in enumerate(keys[:snapshot.blocks]):
                    self._snapshot_pages.setdefault(key, snapshot.first_page + index)
            self._request_snapshots[request.request_id] = snapshot
        snapshot = self._request_snapshots[request.request_id]
        pages = []
        for index in range(start, count):
            key = keys[index]
            if snapshot is not None and index < snapshot.blocks:
                page = FilePage(key, self._store.file, snapshot.first_page + index)
            elif key in self._snapshot_pages:
                page = FilePage(key, self._store.file, self._snapshot_pages[key])
            else:
                page = self._strata_storage.locate(key)
            if page is None:
                if not self._strata_host.resident(key):
                    break
                page = FilePage(key, None, 0)
            pages.append(page)
        return self._strata_host.prepare(request.request_id, pages)

    def on_new_request(self, request):
        if self.supports(request):
            count = (len(request.prompt_token_ids) - 1) // self._block_size
            self._strata_storage.observe(self.request_keys(request, count))
            lookup = getattr(self, "_arrival_prefix_lookup", None)
            self._prepare(request, lookup(request) if lookup is not None else 0)
            self._strata_host.dispatch()

    def begin_schedule(self):
        self._planned.clear()
        self._bubble_requests.clear()
        self._strata_host.poll()
        for backup, success in self._strata_storage.poll(self._strata_host.referenced_paths):
            self._strata_host.finish_backup(backup.keys, backup.host_slots, success, hits=backup.host_hits)
        self._strata_host.dispatch()

    def estimate(self, request, computed):
        self._prepare(request, computed)
        pages = self._strata_host.ready(request.request_id)
        return Prefill(request.request_id, frozenset(page.key for page in pages),
                       max(1, request.num_prompt_tokens - computed - len(pages) * self._block_size))

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if not self._prepare(request, num_computed_tokens):
            return 0, False
        request_id = request.request_id
        policy = self._prefetch_policy
        warmup = self._options.get("verify_id_prefix")
        if warmup and request_id.startswith(warmup):
            policy = "wait_complete"
        try:
            pages = self._strata_host.select(request_id, policy=policy, timeout=self._prefetch_timeout)
        except OSError as error:
            LOGGER.warning("Strata prefetch failed for %s, recomputing the prefix: %s", request_id, error)
            self._strata_host.cancel(request_id)
            return 0, False
        if pages is None:
            return None, False
        asynchronous = bool(pages) and request_id in self._bubble_requests
        if pages:
            self._planned[request_id] = num_computed_tokens // self._block_size, pages, asynchronous
        return len(pages) * self._block_size, asynchronous

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        request_id = request.request_id
        if not num_external_tokens:
            self._strata_host.cancel(request_id)
            return
        offset, pages, asynchronous = self._planned.pop(request_id)
        targets = tuple(blocks.get_block_ids()[0][offset:offset + len(pages)])
        if len(targets) != len(pages):
            raise RuntimeError("vLLM did not allocate all Strata destination blocks")
        self._strata_loads.append(Load(request_id, targets, self._strata_host.claim(request_id, pages), asynchronous))

    def queue_backup(self, keys, blocks, *, eviction=False):
        pairs = [(key, block) for key, block in zip(keys, blocks) if key not in self._snapshot_pages]
        if not pairs:
            return
        keys, blocks = zip(*pairs)
        backup = self._strata_storage.backup(keys, blocks, eviction=eviction)
        if backup is None:
            return
        path, slots, hits = self._strata_host.reserve_backup(backup.keys, pool_only=self._shared_host_pool)
        if self._shared_host_pool:
            admitted = [(key, block, slot, hit) for key, block, slot, hit in
                        zip(backup.keys, backup.blocks, slots, hits, strict=True) if slot >= 0]
            if not admitted:
                return
            keys, blocks, slots, hits = zip(*admitted)
            backup = replace(backup, keys=keys, blocks=blocks)
        backup = replace(backup, host_path=path, host_slots=slots, host_hits=hits)
        self._strata_storage.submit(backup)
        self._strata_saves.append((eviction, backup))

    def request_finished(self, request, block_ids):
        self._strata_host.cancel(request.request_id)
        self._request_keys.pop(request.request_id, None)
        self._request_snapshots.pop(request.request_id, None)
        return False, None

    def build_connector_meta(self, scheduler_output):
        metadata = StrataMetadata(self._strata_loads, self._strata_saves)
        self._strata_loads, self._strata_saves = [], []
        self._strata_host.dispatch()
        return metadata

    def release_sync(self, metadata):
        for load in metadata.loads:
            if not load.asynchronous:
                self._strata_host.release(load.request_id)

    def update_connector_output(self, connector_output):
        for request_id in connector_output.finished_recving or ():
            self._strata_host.release(request_id)

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._get_connector_metadata()
        self._sync_layers = {}
        self._layer_waits.clear()
        if (forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL
                and any(not load.asynchronous for load in metadata.loads)):
            raise RuntimeError("Strata layer-wise reload requires attention outside the full graph")
        for eviction, backup in metadata.saves:
            if eviction:
                self._submit_backup(backup, before_overwrite=True)
        if not metadata.loads:
            return
        # Previous steps may still be using an HBM block the scheduler reassigned.
        after = torch.npu.Event()
        after.record(torch.npu.current_stream())
        for asynchronous in (False, True):
            loads = [load for load in metadata.loads if load.asynchronous == asynchronous]
            if not loads:
                continue
            page_bytes = self._store.page_bytes
            layers = {}
            for name in self._layer_order:
                layers[name] = [(slot * page_bytes + offset, base + block * size, size)
                                for load in loads for block, slot in zip(load.blocks, load.host.slots)
                                for base, offset, size in self._layer_planes[name]]
            start = perf_counter_ns()
            events, complete = self._loader.submit_layers(loads[0].host.path, layers, after)
            self._loading.append((loads, complete, start))
            if not asynchronous:
                self._sync_layers = events

    def wait_for_layer_load(self, layer_name):
        future = self._sync_layers.get(layer_name)
        if future is not None:
            # The future publishes the event as soon as it is enqueued on the copy stream.
            torch.npu.current_stream().wait_event(future.result())
            self._layer_waits.add(layer_name)

    def wait_for_save(self):
        if self._sync_layers.keys() - self._layer_waits:
            raise RuntimeError("The Ascend attention backend did not wait for all Strata KV layers")
        for eviction, backup in self._get_connector_metadata().saves:
            if not eviction:
                self._submit_backup(backup)

    def _submit_backup(self, backup, *, before_overwrite=False):
        if self._shared_host_pool:
            self._submit_pooled_backup(backup, before_overwrite=before_overwrite)
            return
        targets = []
        with torch.inference_mode():
            indexes = torch.tensor(backup.blocks, device=self._planes[0][0].device, dtype=torch.long)
            # Gather on the model stream before the allocator can overwrite its blocks.
            gathered = [plane.index_select(0, indexes) for plane, _ in self._planes]
            self._backup_stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(self._backup_stream):
                for selected in gathered:
                    target = torch.empty(selected.shape, dtype=selected.dtype, device="cpu", pin_memory=True)
                    target.copy_(selected, non_blocking=True)
                    targets.append(target)
                event = torch.npu.Event()
                event.record(self._backup_stream)
        if before_overwrite:
            event.synchronize()
        future = self._saver.submit(self._save, backup, targets, gathered, event)
        self._backups.add(future)

    def _submit_pooled_backup(self, backup, *, before_overwrite):
        # Reuse immutable resident pages and DMA new pages into reserved pool slots.
        copies = [(block, slot) for block, slot, hit in
                  zip(backup.blocks, backup.host_slots, backup.host_hits, strict=True) if not hit]
        gathered = []
        with torch.inference_mode():
            if copies:
                indexes = torch.tensor([block for block, _ in copies], device=self._planes[0][0].device,
                                       dtype=torch.long)
                gathered = [plane.index_select(0, indexes) for plane, _ in self._planes]
                self._backup_stream.wait_stream(torch.npu.current_stream())
                page_bytes = self._store.page_bytes
                offset = 0
                spans = []
                for selected, (_, size) in zip(gathered, self._planes, strict=True):
                    source = selected.data_ptr()
                    spans.extend((slot * page_bytes + offset, source + index * size, size)
                                 for index, (_, slot) in enumerate(copies))
                    offset += size
                self._loader.copy_to_pool(backup.host_path, self._backup_stream, spans)
            event = torch.npu.Event()
            event.record(self._backup_stream)
        if before_overwrite:
            event.synchronize()
        self._backups.add(self._saver.submit(self._save, backup, None, gathered, event))

    def _save(self, backup, planes, _gathered, event):
        temporary = backup.file.with_suffix(".tmp")
        try:
            event.synchronize()
            memory = SharedPages(None, path=backup.host_path)
            try:
                with temporary.open("wb") as out, memoryview(memory.mapping) as view:
                    page_bytes = self._store.page_bytes
                    if planes is None:
                        for slot in backup.host_slots:
                            out.write(view[slot * page_bytes:(slot + 1) * page_bytes])
                    else:
                        raw = [plane.view(torch.uint8).numpy().reshape(len(backup.blocks), -1) for plane in planes]
                        for index, slot in enumerate(backup.host_slots):
                            offset = slot * page_bytes
                            for plane in raw:
                                data = plane[index]
                                out.write(data)
                                if slot >= 0:
                                    C.memmove(memory.address + offset, data.ctypes.data, data.nbytes)
                                offset += data.nbytes
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(temporary, backup.file)
            finally:
                memory.close()
        except BaseException:
            temporary.unlink(missing_ok=True)
            backup.file.with_suffix(".failed").touch()
            raise

    def get_finished(self, finished_req_ids):
        loaded = set()
        for batch in self._loading[:]:
            loads, complete, start = batch
            if loads[0].asynchronous and not complete.done():
                continue
            # Forward has been submitted. Finish synchronous telemetry before the
            # scheduler can release its host slots, including warmup readback.
            done = complete.result()
            self._loading.remove(batch)
            for load in loads:
                if load.asynchronous:
                    loaded.add(load.request_id)
                self._report_load(load, start, done)
        for future in tuple(self._backups):
            if future.done():
                self._backups.remove(future)
                try:
                    future.result()
                except Exception:
                    LOGGER.exception("Strata KV backup failed")
        return None, loaded or None

    def _report_load(self, load, start, done):
        if self._stats is None:
            return
        blocks = len(load.blocks)
        page_bytes = self._store.page_bytes
        counters = load.host.counters
        read = counters["fetched_pages"]
        row = {"request_id": load.request_id, "implementation": "strata",
               "strata_backend": self._loader.backend, "blocks": blocks, "bytes": blocks * page_bytes,
               "storage_bytes": read * page_bytes, "cached_pages": blocks - read, "recovered_pages": 0,
               "host_cache_ns": 0, "ready_ms": (done - load.host.submitted_ns) / 1e6, "upload_ns": done - start,
               "read_calls": counters.get("read_calls", 0), "disk_ns": counters.get("disk_ns", 0),
               "strata_decode_overlap": load.asynchronous}
        prefix = self._options.get("verify_id_prefix")
        if prefix and load.request_id.startswith(prefix):
            host = self._loader.host_address(load.host.path)
            for block, slot in zip(load.blocks, load.host.slots):
                for planes in self._layer_planes.values():
                    for base, offset, size in planes:
                        expected = C.string_at(host + slot * page_bytes + offset, size)
                        if self._device.download(base + block * size, size) != expected:
                            raise RuntimeError(f"Strata HBM check failed for {load.request_id}")
            row["verified_device_bytes"] = row["bytes"]
        self._stats.write(json.dumps(row) + "\n")

    def shutdown(self):
        if self._saver is not None:
            self._saver.shutdown(wait=True)
        if self._loader is not None:
            self._loader.close()
        if self._strata_host is not None:
            self._strata_host.close()
        if self._strata_storage is not None:
            self._strata_storage.close()
        super().shutdown()


class StrataScheduler(Scheduler):
    """Apply Strata selection ahead of the native vLLM block allocator."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.connector, StrataConnector) or self.policy.name != "FCFS":
            raise ValueError("Strata requires its connector and vLLM's FCFS allocator")
        self.connector._arrival_prefix_lookup = self._device_prefix_tokens
        self._io_only = self.connector._options.get("strata_io_only", False)
        self._load_ratio = self.connector._options.get("strata_load_ratio", 100)
        self._delay_tokens = self.connector._options.get("strata_delay_tokens", 100)
        if self._load_ratio <= 0 or self._delay_tokens < 0:
            raise ValueError("Strata needs a positive load ratio and a nonnegative delay threshold")
        self._write_back = self.connector._strata_storage.policy == "write_back"
        self._device_pages = {}
        self._evictions = {}
        self._scheduling = False
        if self._write_back:
            if self.needs_kv_cache_zeroing:
                raise ValueError("Strata write-back requires the full-attention block allocator")
            pool = self.kv_cache_manager.block_pool
            evict = pool._maybe_evict_cached_block

            def record_eviction(block):
                prior = self._device_pages.pop(block.block_id, None)
                if self._scheduling and prior is not None and prior[0] == block.block_hash:
                    self._evictions[prior[1]] = block.block_id
                return evict(block)

            pool._maybe_evict_cached_block = record_eviction

    def _device_prefix_tokens(self, request):
        manager = self.kv_cache_manager
        if not manager.enable_caching or request.skip_reading_prefix_cache:
            return 0
        _, tokens = manager.coordinator.find_longest_cache_hit(
            request.block_hashes, request.num_tokens - 1
        )
        return tokens

    def schedule(self):
        self._scheduling = True
        try:
            return self._schedule_strata()
        finally:
            self._scheduling = False

    def _schedule_strata(self):
        connector = self.connector
        connector.begin_schedule()
        if self._io_only:
            return super().schedule()
        slots = self.max_num_running_reqs - len(self.running)
        if slots <= 0:
            return super().schedule()
        original = list(self.skipped_waiting) + list(self.waiting)
        waiting = [request for request in original if not self._is_blocked_waiting_status(request.status)]
        if not waiting:
            return super().schedule()
        parked, estimates = [], []
        block_size = connector._block_size
        transient = TransientPrefixes(block_size, self._delay_tokens)
        for running in self.running:
            tokens = running.prompt_token_ids
            if running.num_computed_tokens < running.num_prompt_tokens and connector.supports(running):
                keys = connector.request_keys(running, (len(tokens) - 1) // block_size)
                transient.mark(keys, running.num_computed_tokens)
        for request in waiting:
            supported = connector.supports(request)
            computed = self.kv_cache_manager.get_computed_blocks(request)[1] if supported else 0
            estimate = connector.estimate(request, computed)
            if supported:
                tokens = request.prompt_token_ids
                keys = connector.request_keys(request, (len(tokens) - 1) // block_size)
                ready = computed + len(estimate.load) * block_size
                if transient.should_defer(keys, ready):
                    parked.append(request)
                    continue
                transient.mark(keys, ready)
            estimates.append(estimate)
        compute_in_progress = sum(max(1, request.num_tokens - request.num_computed_tokens)
                                  for request in self.running)
        token_budget = max(1, self.max_num_scheduled_tokens - compute_in_progress)
        batch = form_batch(estimates, slots, load_ratio=self._load_ratio, tokens_per_page=block_size,
                           token_budget=token_budget)
        if batch and any(request.num_output_tokens for request in self.running):
            loads = set().union(*(item.load for item in batch))
            if len(loads) * connector._block_size > self._load_ratio * sum(item.compute for item in batch):
                connector._bubble_requests.update(item.request_id for item in batch if item.load)
        self.waiting.remove_requests(waiting)
        self.skipped_waiting.remove_requests(waiting)
        selected = {item.request_id for item in batch}
        for item in batch:
            self.waiting.add_request(self.requests[item.request_id])
        parked_ids = {request.request_id for request in parked}
        deferred = parked + [request for request in waiting
                             if request.request_id not in selected and request.request_id not in parked_ids]
        try:
            return super().schedule()
        finally:
            for request in reversed(deferred):
                self.waiting.prepend_request(request)

    def _build_kv_connector_meta(self, connector, scheduler_output):
        if self._evictions:
            connector.queue_backup(tuple(self._evictions), tuple(self._evictions.values()), eviction=True)
            self._evictions.clear()
        pool = self.kv_cache_manager.block_pool
        for request_id, tokens in scheduler_output.num_scheduled_tokens.items():
            request = self.requests[request_id]
            if not connector.supports(request):
                continue
            blocks = self.kv_cache_manager.get_block_ids(request_id)[0]
            count = min(request.num_computed_tokens + tokens, request.num_tokens) // connector._block_size
            keys = connector.request_keys(request, min(count, len(blocks)))
            if self._write_back:
                for key, block in zip(keys, blocks):
                    block_hash = pool.blocks[block].block_hash
                    if block_hash is not None:
                        self._device_pages[block] = block_hash, key
            else:
                connector.queue_backup(keys, blocks)
        return super()._build_kv_connector_meta(connector, scheduler_output)

    def update_from_output(self, scheduler_output, model_runner_output):
        self.connector.release_sync(scheduler_output.kv_connector_metadata)
        return super().update_from_output(scheduler_output, model_runner_output)


class AsyncStrataScheduler(StrataScheduler, AsyncScheduler):
    """Pipeline FIFO model steps with Strata's existing I/O and backup hooks."""
