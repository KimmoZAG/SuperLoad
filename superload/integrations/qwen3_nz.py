"""Opt-in single-card Qwen3 GQA NZ cache for vLLM-Ascend 0.23."""

import os
from functools import cache
from itertools import accumulate

import torch
import torch_npu
from vllm_ascend.worker.worker import NPUWorker


def cache_locations(block_table, lengths, block_size):
    device = block_table.device
    rows = torch.tensor([row for row, length in enumerate(lengths) for _ in range(length)], device=device)
    positions = torch.tensor([pos for length in lengths for pos in range(length)], device=device)
    block_ids = block_table[rows, positions // block_size].long()
    return block_ids, positions % block_size


def gather_tokens(plane, block_ids, offsets, heads, head_dim):
    tokens = plane.permute(0, 2, 1, 3)[block_ids, offsets]
    return tokens.reshape(-1, heads, head_dim).contiguous()


def paged_nz_prefill(query, key_cache, value_cache, block_table, query_ends, kv_lengths,
                     attn_mask, num_heads, num_kv_heads, scale):
    block_size = key_cache.shape[-2]
    shape = (-1, num_kv_heads, query.shape[-1] // 16, block_size, 16)
    result, _ = torch_npu.npu_fused_infer_attention_score_v2(
        query, key_cache.view(shape), value_cache.view(shape),
        block_table=block_table, block_size=block_size, input_layout="TND",
        actual_seq_qlen=query_ends, actual_seq_kvlen=kv_lengths,
        atten_mask=attn_mask, sparse_mode=3, num_query_heads=num_heads,
        num_key_value_heads=num_kv_heads, softmax_scale=scale,
    )
    return result


class NZWorker(NPUWorker):
    def init_device(self):
        install()
        return super().init_device()


@cache
def install():
    from vllm.v1.kv_cache_interface import FullAttentionSpec
    from vllm.v1.worker.utils import bind_kv_cache
    from vllm_ascend.attention.attention_v1 import (
        AscendAttentionBackendImpl,
        AscendAttentionState,
        notify_kv_cache_written,
    )
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

    forward_nd = AscendAttentionBackendImpl.forward_impl
    enable_paged_prefill = os.environ.get("SUPERLOAD_QWEN3_NZ_PAGED_PREFILL") == "1"

    def paged_decode(self, query, key_cache, value_cache, block_table, lengths):
        # Reinterpret the packed NZ pages for the paged BNSD kernel without a copy.
        block_size = key_cache.shape[-2]
        shape = (-1, self.num_kv_heads, self.head_size // 16, block_size, 16)
        result, _ = torch_npu.npu_fused_infer_attention_score(
            query.unsqueeze(2), key_cache.view(shape), value_cache.view(shape),
            input_layout="BNSD", num_heads=self.num_heads, num_key_value_heads=self.num_kv_heads,
            scale=self.scale, block_table=block_table.contiguous(), block_size=block_size,
            actual_seq_lengths_kv=lengths,
        )
        return result.squeeze(2)

    def initialize_kv_cache_tensors(runner, config):
        if runner.model_config.hf_text_config.model_type not in {"qwen3", "qwen3_moe"}:
            raise ValueError("Qwen3 GQA NZ supports Qwen3 Dense and MoE")
        caches = {}
        specs = runner._get_layer_kv_cache_specs(config)
        for allocation in config.kv_cache_tensors:
            if len(allocation.shared_by) != 1:
                raise ValueError("Qwen3 GQA NZ requires one allocation per attention layer")
            layer = allocation.shared_by[0]
            spec = specs[layer]
            if (not isinstance(spec, FullAttentionSpec) or spec.dtype != torch.bfloat16
                    or spec.block_size != 128 or spec.head_size != 128 or spec.head_size_v != spec.head_size):
                raise ValueError(f"Unsupported NZ attention cache specification for {layer}: {spec}")
            if allocation.size != config.num_blocks * spec.page_size_bytes:
                raise ValueError(f"Unexpected NZ page padding for {layer}")
            shape = (config.num_blocks, spec.num_kv_heads * spec.head_size // 16, spec.block_size, 16)
            caches[layer] = tuple(torch.empty(shape, dtype=spec.dtype, device=runner.device) for _ in range(2))
        if set(caches) != set(specs):
            raise ValueError("Qwen3 GQA NZ requires every attention layer to have a private K/V pair")
        for pair in caches.values():
            if any(torch_npu.get_npu_format(cache) != 0 for cache in pair):
                raise ValueError("Unexpected NPU allocation format")
        bind_kv_cache(caches, runner.compilation_config.static_forward_context, runner.kv_caches)
        return caches

    def reshape_and_cache(self, query, key, value, kv_cache, metadata, output):
        if len(kv_cache) == 2:
            end = metadata.num_actual_tokens
            torch_npu.npu_scatter_pa_kv_cache(
                key[:end].contiguous(), value[:end].contiguous(), kv_cache[0], kv_cache[1],
                metadata.slot_mapping[:end].contiguous(),
            )
            notify_kv_cache_written()
        return query, key, value, output

    def forward_impl(self, query, key, value, kv_cache, metadata, output):
        state = metadata.attn_state
        if state == AscendAttentionState.PrefillNoCache:
            return forward_nd(self, query, key, value, kv_cache, metadata, output)

        key_cache, value_cache = kv_cache
        lengths_kv = metadata.seq_lens_list
        ends_q = metadata.actual_seq_lengths_q
        count = ends_q[-1]
        block_table = metadata.block_tables[:len(lengths_kv)]
        if state == AscendAttentionState.DecodeOnly:
            output[:count].copy_(paged_decode(
                self, query[:count], key_cache, value_cache, block_table, lengths_kv,
            ))
            return output

        decode_rows = 0
        if state == AscendAttentionState.ChunkedPrefill:
            candidates = metadata.num_decodes
            if (0 < candidates < len(lengths_kv) and metadata.num_decode_tokens == candidates
                    and ends_q[:candidates] == list(range(1, candidates + 1))):
                decode_rows = candidates
                output[:decode_rows].copy_(paged_decode(
                    self, query[:decode_rows], key_cache, value_cache,
                    block_table[:decode_rows], lengths_kv[:decode_rows],
                ))

        lengths_kv = lengths_kv[decode_rows:]
        ends_q = [end - decode_rows for end in ends_q[decode_rows:]]
        block_table = block_table[decode_rows:].contiguous()
        if enable_paged_prefill and state in (AscendAttentionState.ChunkedPrefill,
                                              AscendAttentionState.PrefillCacheHit):
            output[decode_rows:count].copy_(paged_nz_prefill(
                query[decode_rows:count], key_cache, value_cache, block_table, ends_q, lengths_kv,
                metadata.attn_mask, self.num_heads, self.num_kv_heads, self.scale,
            ))
            return output

        # The runner creates this metadata per batch and shares it among the
        # layers in the full-attention KV cache group.
        locations = getattr(metadata, "_nz_prefill_locations", None)
        if locations is None:
            locations = cache_locations(block_table, lengths_kv, key_cache.shape[-2])
            metadata._nz_prefill_locations = locations
        block_ids, offsets = locations
        key = gather_tokens(key_cache, block_ids, offsets, self.num_kv_heads, self.head_size)
        value = gather_tokens(value_cache, block_ids, offsets, self.num_kv_heads, self.head_size)
        result, _ = torch_npu.npu_fused_infer_attention_score(
            query[decode_rows:count], key, value, input_layout="TND", num_heads=self.num_heads,
            num_key_value_heads=self.num_kv_heads, scale=self.scale, sparse_mode=3,
            atten_mask=metadata.attn_mask,
            actual_seq_lengths=ends_q, actual_seq_lengths_kv=list(accumulate(lengths_kv)),
        )
        output[decode_rows:count].copy_(result)
        return output

    NPUModelRunner.initialize_kv_cache_tensors = initialize_kv_cache_tensors
    AscendAttentionBackendImpl.reshape_and_cache = reshape_and_cache
    AscendAttentionBackendImpl.forward_impl = forward_impl
