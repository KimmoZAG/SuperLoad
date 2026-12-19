"""Reload native MLA NZ stripes and share completed prefixes through vLLM."""

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

from .nz_stripes import (
    HALF_PAGE_REUSE_MODES, NATIVE_LAYOUT, NZ_REUSE_MODES, NZ_STRIPE_TOKENS,
    NZPage, NZPrefixKey, PendingNZStripes,
)
from .prefix_store import nz_prefix_keys, page_keys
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
        if self._block_size != NZ_STRIPE_TOKENS:
            raise ValueError("MLA NZ reload requires 128-token kernel blocks")
        mode = self._options.get("nz_prefix_reuse", "native")
        if mode not in NZ_REUSE_MODES:
            raise ValueError("invalid NZ prefix reuse mode")
        self._pending_stripes = (
            PendingNZStripes(max_wait_ms=self._options.get("nz_prefix_wait_ms"))
            if mode == "native" and self._store is not None and vllm_config.cache_config.enable_prefix_caching
            else None
        )
        self._prefix_matches = {} if self._pending_stripes is not None and (
            self._options.get("nz_prefix_wait_ms") is not None) else None
        self._page_aliases = {}
        self._suffix_path = Path(self._options["path"]) / "suffixes.bin"
        if mode in HALF_PAGE_REUSE_MODES and not self._suffix_path.is_file():
            raise ValueError("historical half-page modes require a snapshot seeded with that mode")
        self._reuse_hbm = mode in {"hbm", "hybrid"}
        self._reuse_staged = mode in {"staged", "hybrid"}
        self._prefix_tokens = self._options.get("nz_prefix_tokens", self._block_size // 2)
        if self._store is not None and (self._reuse_hbm or self._reuse_staged):
            index = json.loads(self._store.manifest.read_bytes())["nz_prefix"]
            self._prefix_digests = tuple(bytes.fromhex(digest) for digest in index["digests"])
            if (index["tokens"] != self._prefix_tokens or len(self._prefix_digests) != self._store.pages
                    or any(len(digest) != 32 for digest in self._prefix_digests)):
                raise ValueError("NZ prefix index does not match the snapshot")
        self._resident = {}
        self._expected_donors = {}
        self._marked_resident = set()
        self._request_blocks = {}
        self._hbm_trace = {}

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
        if self._reuse_hbm or self._reuse_staged:
            layout = self._inspect_kv_cache_layout(kv_caches)
            self._nz_page = NZPage(self._block_size, self._prefix_tokens, tuple(item[3] for item in layout))
            self._options["stripe_path"] = self._suffix_path
            self._options["stripe_bytes"] = self._nz_page.suffix_bytes
            self._options["nz_page"] = self._nz_page
        if self._options.get("nz_canonical_pages"):
            self._page_aliases = self._open_store().read_native_aliases()
        super().register_kv_caches(kv_caches)

    def build_connector_meta(self, output):
        metadata = super().build_connector_meta(output)
        if self._pending_stripes is not None:
            # vLLM publishes external blocks in its prefix cache as it promotes the producer.
            for request in output.scheduled_new_reqs:
                self._pending_stripes.discard(request.req_id)
            for request_id in (*output.scheduled_cached_reqs.req_ids, *output.finished_req_ids):
                self._pending_stripes.discard(request_id)
        if not self._reuse_hbm:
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
                metadata.nz_writes.append(blocks[position])
        metadata.nz_zeroed = getattr(output, "new_block_ids_to_zero", None) or ()
        for request in output.finished_req_ids:
            self._request_blocks.pop(request, None)
        return metadata

    def start_load_kv(self, forward_context, **kwargs):
        if self._reuse_hbm:
            self._mark_completed_pages()
            metadata = self._get_connector_metadata()
            if metadata.nz_unknown_write:
                self._resident.clear()
                self._expected_donors.clear()
            for block in (*metadata.nz_zeroed, *metadata.nz_writes):
                self._resident.pop(block, None)
                self._expected_donors.pop(block, None)
            for transfer in metadata.transfers:
                for block in transfer.block_ids:
                    self._resident.pop(block, None)
                    self._expected_donors[block] = transfer.request_id
        super().start_load_kv(forward_context, **kwargs)

    def get_num_new_matched_tokens(self, request, num_computed_tokens, *, at_arrival=False):
        count, asynchronous = super().get_num_new_matched_tokens(request, num_computed_tokens, at_arrival=at_arrival)
        if (count and not at_arrival and self._pending_stripes is not None
                and not request.skip_reading_prefix_cache):
            first = num_computed_tokens // self._block_size
            end = first + count // self._block_size
            if self._pending_stripes.should_wait_for_prefix(request.request_id, request.block_hashes[first:end]):
                return None, False
        return count, asynchronous

    def _match_snapshot(self, request, num_computed_tokens=0):
        if self._prefix_matches is None or getattr(request, "resumable", False):
            return super()._match_snapshot(request, num_computed_tokens)
        tokens = request.prompt_token_ids
        cached = self._prefix_matches.get(request.request_id)
        if cached is None or cached[0] is not tokens:
            extent = super()._match_snapshot(request)
            self._prefix_matches[request.request_id] = (tokens, extent)
        else:
            _, extent = cached
        if extent is not None and extent.blocks * self._block_size > num_computed_tokens:
            return extent
        return None

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if not num_external_tokens:
            return
        track_pending = self._pending_stripes is not None and not request.skip_reading_prefix_cache
        reuse_half_pages = self._reuse_hbm or self._reuse_staged
        if not (track_pending or reuse_half_pages):
            return
        transfer = self._to_load[request.request_id]
        count = len(transfer.block_ids)
        extent = self._match_snapshot(request)
        start = extent.blocks - count
        if track_pending:
            hashes = tuple(request.block_hashes[start:start + count])
            self._pending_stripes.record(request.request_id, hashes, transfer.block_ids)
        if reuse_half_pages:
            tokens = request.prompt_token_ids
            prefixes = nz_prefix_keys(tokens, self._block_size, self._prefix_tokens, start, count)
            complete = page_keys(tokens, self._block_size, count, start=start)
            first = transfer.first_page
            keys = tuple(NZPrefixKey(prefix + digest, page) for prefix, digest, page in
                         zip(prefixes, self._prefix_digests[first:first + count], complete, strict=True))
            self._to_load[request.request_id] = replace(transfer, nz_prefix_keys=keys)

    def update_connector_output(self, output):
        if self._pending_stripes is not None and output.invalid_block_ids:
            self._pending_stripes.discard_invalid(output.invalid_block_ids)
        super().update_connector_output(output)

    def request_finished(self, request, block_ids):
        if self._prefix_matches is not None:
            self._prefix_matches.pop(request.request_id, None)
        if self._pending_stripes is not None:
            self._pending_stripes.discard(request.request_id)
        return super().request_finished(request, block_ids)

    def _submit_transfer(self, transfer, destinations):
        if not transfer.nz_prefix_keys:
            if self._page_aliases:
                first = transfer.first_page
                pages = (self._page_aliases.get(page, page) for page in range(first, first + len(destinations)))
                return self._scheduler.submit_scattered(pages, destinations)
            return super()._submit_transfer(transfer, destinations)
        submitted_ns = perf_counter_ns()
        pages = tuple(range(transfer.first_page, transfer.first_page + len(destinations)))
        targets = list(destinations)
        sources = defaultdict(dict)
        hbm_pages = 0
        copy_ns = 0
        if self._reuse_hbm:
            for block, key in self._resident.items():
                sources[key.shared][key.page] = block
        for offset, (key, target) in enumerate(zip(transfer.nz_prefix_keys, destinations, strict=True)):
            source = next((block for page, block in sources.get(key.shared, {}).items() if page != key.page), None)
            if source is None:
                continue
            start = perf_counter_ns()
            self._scheduler.copy_nz_prefix(self._device_spans((source,))[0], target)
            copy_ns += perf_counter_ns() - start
            targets[offset] = self._nz_page.spans(target, suffix=True)
            hbm_pages += 1
        result = self._scheduler.submit_mixed(pages, targets, logical_pages=len(targets),
                                              prefix_keys=transfer.nz_prefix_keys if self._reuse_staged else (),
                                              submitted_ns=submitted_ns)
        self._hbm_trace[transfer.request_id] = {"hbm_prefix_bytes": hbm_pages * self._nz_page.prefix_bytes,
                                                "hbm_prefix_copy_ns": copy_ns}
        return result

    def _transfer_trace(self, transfer):
        return self._hbm_trace.pop(transfer.request_id, {})

    def _mark_completed_pages(self):
        for request_id, (future, transfer) in self._active.items():
            if (request_id not in self._marked_resident and future is not None and future.done()
                    and not future.cancelled() and future.exception() is None):
                self._marked_resident.add(request_id)
                for block, key in zip(transfer.block_ids, transfer.nz_prefix_keys, strict=True):
                    if self._expected_donors.get(block) == request_id:
                        self._resident[block] = key

    def get_finished(self, finished_req_ids):
        if self._reuse_hbm:
            self._mark_completed_pages()
        result = super().get_finished(finished_req_ids)
        self._marked_resident.intersection_update(self._active)
        return result
