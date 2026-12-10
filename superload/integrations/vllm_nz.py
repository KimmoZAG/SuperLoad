"""Native MLA NZ snapshots with conservative first-stripe reuse."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

from .nz_stripes import FirstStripe, NATIVE_LAYOUT, NZ_ROW_BYTES, ResidentPage
from .vllm_ascend import SuperLoadConnector


class NZSuperLoadConnector(SuperLoadConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        if self._options.get("policy") != "superload":
            raise ValueError("NZSuperLoad requires the SuperLoad transfer policy")
        if vllm_config.scheduler_config.async_scheduling and not self._options.get("allow_async_mla_nz"):
            raise ValueError("asynchronous NZSuperLoad is available only in explicit MLA experiments")
        if (self._mode != "load" or not vllm_config.model_config.is_deepseek_mla
                or not (vllm_config.additional_config or {}).get("enable_kv_nz")):
            raise ValueError("MLA NZ reload expects the native consumer backend")
        self._stripe_tokens = int(self._options["stripe_tokens"])
        self._repair = self._options.get("repair_first_stripe", False)
        self._resident = {}
        self._marked_resident = set()
        self._request_blocks = {}
        self._slot_trace = {} if self._options.get("trace_reload") else None

    def _inspect_kv_cache_layout(self, kv_caches):
        layout = super()._inspect_kv_cache_layout(kv_caches)
        for entry in layout:
            _, shape, dtype, size = entry[:4]
            if (dtype != "torch.bfloat16" or len(shape) != 3 or shape[0] != self._block_size
                    or shape[1] != 1 or shape[-1] % 16
                    or size != self._block_size * shape[1] * shape[-1] * 2):
                raise ValueError("unexpected BF16 NZ cache block shape or padding")
            if entry[4:] != [NATIVE_LAYOUT]:
                raise ValueError("expected a native MLA NZ cache")
        return layout

    def register_kv_caches(self, kv_caches):
        layout = self._inspect_kv_cache_layout(kv_caches)
        self._stripe = FirstStripe(self._block_size, self._stripe_tokens, tuple(item[3] for item in layout))
        # The consumer can still use PA writes for prefill. Track only rows that
        # are covered by the first stripe under either the ND or NZ indexing.
        self._safe_rows = (self._stripe_tokens * NZ_ROW_BYTES
                           // (max(self._stripe.plane_bytes) // self._block_size))
        if self._mode == "load":
            self._options["stripe_path"] = Path(self._options["path"]) / "first-stripes.bin"
            self._options["stripe_bytes"] = self._stripe.byte_count
        super().register_kv_caches(kv_caches)

    def build_connector_meta(self, output):
        metadata = super().build_connector_meta(output)
        if self._mode == "seed":
            return metadata
        starts = {}
        for request in output.scheduled_new_reqs:
            self._request_blocks[request.req_id] = list(request.block_ids[0])
            starts[request.req_id] = request.num_computed_tokens
        cached = output.scheduled_cached_reqs
        for request, new, start in zip(cached.req_ids, cached.new_block_ids, cached.num_computed_tokens, strict=True):
            if request in cached.resumed_req_ids:
                self._request_blocks[request] = list(new[0]) if new else []
            elif new:
                self._request_blocks.setdefault(request, []).extend(new[0])
            starts[request] = start
        metadata.nz_writes = []
        metadata.nz_unknown_write = False
        for request, tokens in output.num_scheduled_tokens.items():
            if not tokens:
                continue
            first = starts.get(request)
            blocks = self._request_blocks.get(request)
            if first is None or not blocks or (first + tokens - 1) // self._block_size >= len(blocks):
                metadata.nz_unknown_write = True
                continue
            end = first + tokens
            for position in range(first // self._block_size, (end - 1) // self._block_size + 1):
                metadata.nz_writes.append((blocks[position], min(self._block_size, end - position * self._block_size)))
        metadata.nz_zeroed = getattr(output, "new_block_ids_to_zero", None) or ()
        for request in output.finished_req_ids:
            self._request_blocks.pop(request, None)
        return metadata

    def start_load_kv(self, forward_context, **kwargs):
        if self._mode == "seed":
            return
        if self._completion is not None:
            self._mark_completed_pages()
        metadata = self._get_connector_metadata()
        if metadata.nz_unknown_write:
            self._resident.clear()
        for block in metadata.nz_zeroed:
            self._resident.pop(block, None)
        for block, end in metadata.nz_writes:
            resident = self._resident.get(block)
            if resident is not None:
                resident.note_write(end if end <= self._safe_rows else self._block_size)
        super().start_load_kv(forward_context, **kwargs)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if num_external_tokens and request.sampling_params is not None:
            extras = request.sampling_params.extra_args or {}
            if extras.get("allow_stripe_repair") is False:
                transfer = self._to_load[request.request_id]
                self._to_load[request.request_id] = replace(transfer, allow_stripe_repair=False)

    def _submit_transfer(self, transfer, destinations):
        pages = range(transfer.first_page, transfer.first_page + len(destinations))
        spans = []
        occupancy = Counter() if self._slot_trace is not None else None
        for page, block, target in zip(pages, transfer.block_ids, destinations, strict=True):
            resident = self._resident.pop(block, None)
            if occupancy is not None:
                state = resident.slot_state(page, self._stripe_tokens) if resident else "untracked"
                occupancy[state] += 1
            if self._repair and transfer.allow_stripe_repair and resident and resident.can_repair(
                    page, self._stripe_tokens):
                target = self._stripe.spans(target)
            spans.append(target)
        if occupancy is not None:
            self._slot_trace[transfer.request_id] = dict(occupancy)
        if spans == list(destinations) and not self._options.get("byte_staging"):
            return super()._submit_transfer(transfer, destinations)
        return self._scheduler.submit_mixed(pages, spans, logical_pages=len(destinations))

    def _transfer_trace(self, transfer):
        return {"nz_slot_residency": self._slot_trace.pop(transfer.request_id, {})}

    def _mark_completed_pages(self):
        for request_id, (future, transfer) in self._active.items():
            if (request_id not in self._marked_resident and future is not None and future.done()
                    and not future.cancelled() and future.exception() is None):
                self._marked_resident.add(request_id)
                for offset, block in enumerate(transfer.block_ids):
                    self._resident[block] = ResidentPage(transfer.first_page + offset)

    def get_finished(self, finished_req_ids):
        self._mark_completed_pages()
        result = super().get_finished(finished_req_ids)
        self._marked_resident.intersection_update(self._active)
        return result
