"""Diagnostic only. Repeat the dense TND FIA operator with fixed output and workspace."""

import json
import os
from pathlib import Path

import torch
import torch_npu

from macro.qwen35_cache_worker import CacheWorker, digest, logical
from macro.qwen35_cache_results import live_pages
from macro.qwen35_results import require


def difference(a, b):
    require(a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape, "expected same BF16 layout")
    delta = (a.float() - b.float()).abs()
    require(bool(torch.isfinite(delta).all()), "nonfinite FIA output")
    changed = a.view(torch.int16) != b.view(torch.int16)
    return [int(changed.sum()), int((delta != 0).sum()), float(delta.max())]


def measure(params, result):
    # Copy each result to CPU before reusing the buffer. Never hand the
    # operator an output buffer owned by the model.
    workspace = torch_npu._npu_fused_infer_attention_score_get_max_workspace(**params)
    output = torch.empty_like(result, memory_format=torch.contiguous_format)
    lse = torch.empty(1, device=result.device, dtype=result.dtype)
    buffers = (output, lse, workspace)
    addresses = tuple(t.data_ptr() for t in buffers)
    live = result.detach().cpu().clone()
    runs = []
    for _ in range(4):
        for t in buffers:
            t.zero_()
        torch_npu.npu_fused_infer_attention_score.out(**params, workspace=workspace, out=[output, lse])
        runs.append(output.detach().cpu().clone())
        require(tuple(t.data_ptr() for t in buffers) == addresses, "FIA moved a buffer")
    require(digest(result) == digest(live), "live attention output changed")
    return dict(width=live[0].numel(), live=[digest(x) for x in live],
                fixed=[[digest(x) for x in run] for run in runs],
                differences=[[difference(a, b) for a, b in zip(runs[0], run, strict=True)] for run in runs[1:]],
                versus_live=[difference(a, b) for a, b in zip(live, runs[0], strict=True)])


class FixedWorker(CacheWorker):
    def load_model(self):
        super().load_model()
        base = Path(os.environ["SUPERLOAD_PROBE_PATH"])
        self.fixed_log = base.with_suffix(f".fixed{self.rank}.jsonl").open("x", buffering=1)

    def wrap(self, impl, layer, route, original):
        standard = super().wrap(impl, layer, route, original)

        def probe(*args, **kwargs):
            result = standard(*args, **kwargs)
            if self.event is None or self.step != 4:
                return result
            require(route == "fia" and impl.sinks is None and impl.sliding_window is None
                    and not impl.enable_hamming_sparse and impl.head_size != 512,
                    "unsupported attention route")
            query, key, value, md, _, cache = args
            require(md.causal and md.actual_seq_lengths_q == [1, 2], "expected two causal decode rows")
            key, value, block_size, table, lengths = impl._get_fia_params(key, value, md, cache)
            pages = live_pages(table.tolist(), lengths, key.shape[0], block_size)
            params = dict(query=query, key=key.contiguous(), value=value.contiguous(),
                          num_key_value_heads=impl.num_kv_heads, num_heads=impl.num_heads, scale=impl.scale,
                          atten_mask=md.attn_mask, block_table=table, input_layout="TND", block_size=block_size,
                          actual_seq_lengths=md.actual_seq_lengths_q, actual_seq_lengths_kv=lengths,
                          sparse_mode=3)

            def inputs():
                rows = [logical(params[k], pages[i], lengths[i]) for i in (0, 1) for k in ("key", "value")]
                return dict(cache=rows, query=[digest(x) for x in query], table=digest(table),
                            mask=digest(md.attn_mask) if md.attn_mask is not None else None,
                            qlen=list(md.actual_seq_lengths_q), lengths=list(lengths))

            before = inputs()
            event = measure(params, result)
            require(inputs() == before, "fixed replay changed attention inputs")
            event.update(wave=self.wave, layer=layer, rank=self.rank, **before)
            print(json.dumps(event), file=self.fixed_log)
            return result
        return probe
