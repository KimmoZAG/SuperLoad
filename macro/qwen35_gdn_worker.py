"""Isolated eager TP2 worker for same-input GDN probes. Never use with live traffic."""

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from vllm_ascend.ops import gdn
from vllm_ascend.ops.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
from vllm_ascend.worker.worker import NPUWorker

LAYERS = (0, 1, 38)
CASES = ((1, 0), (2, 0), (2, 1), (4, 0), (4, 3), (8, 0), (8, 7))
PROJECTION_ROWS = CASES + ((128, 0), (128, 127), (1024, 0), (1024, 1023))


def compare(ref, actual):
    if ref.shape != actual.shape or ref.dtype != actual.dtype:
        raise ValueError("incompatible result")
    a, b = (t.detach().contiguous().cpu() for t in (ref, actual))
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("non-finite output")
    delta = (a.double() - b.double()).abs()

    def digest(x):
        return hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest()

    return dict(count=a.numel(), dtype=str(a.dtype), reference=digest(a), actual=digest(b),
                changed=int((a != b).sum()), max_abs=float(delta.max()),
                sse=float(delta.square().sum()), norm_sq=float(a.double().square().sum()))


def stack(tensor, n, pos, dim, length):
    """Keep the target intact. Reverse a shorter piece for the other rows."""
    other = tensor.narrow(dim, 0, length).flip([dim])
    return torch.cat([tensor if i == pos else other for i in range(n)], dim).contiguous()


class ProbeWorker(NPUWorker):
    def load_model(self):
        super().load_model()
        base = Path(os.environ["SUPERLOAD_PROBE_PATH"])
        self.marker = base.with_suffix(".record")
        self.log = base.with_suffix(f".probe{self.rank}.jsonl").open("x", encoding="utf-8", buffering=1)
        self.observed = set()
        for name, mod in self.model_runner.get_model().named_modules():
            if name.endswith(".linear_attn") and ".layers." in name:
                layer = int(name.split(".layers.")[-1].split(".")[0])
                if layer in LAYERS:
                    self.instrument(mod, layer)
                    print("TP2 observer", self.rank, layer, type(mod).__name__, flush=True)

    def instrument(self, mod, layer):
        # Bound the hooks to the selected modules in this test process. Keep
        # the real return values. Only the original call can update the cache.
        original = mod._forward_core

        def core(*args, **kwargs):
            info = gdn.get_forward_context().attn_metadata
            if not info or not self.marker.exists():
                return original(*args, **kwargs)
            record = int(self.marker.read_text())
            meta = info[mod.prefix]
            prefill = meta.num_prefills == 1 and meta.num_decodes == 0
            decode = meta.num_decodes == 1 and meta.num_prefills == 0
            stage = "prefill" if prefill else "decode"
            key = (record, layer, stage)
            if key in self.observed or not (prefill or decode):
                return original(*args, **kwargs)
            if prefill:
                owner, attr, action = gdn, "chunk_gated_delta_rule", self.chunk
            else:
                owner, attr, action = torch.ops._C_ascend, "npu_recurrent_gated_delta_rule", self.recurrent
            op = getattr(owner, attr)

            def call(**params):
                self.observed.add(key)
                return action(key, op, params)

            with patch.object(owner, attr, call):
                return original(*args, **kwargs)

        mod._forward_core = core
        for name in ("in_proj_qkvz", "in_proj_ba", "in_proj_qkv"):
            projection = getattr(mod, name, None)
            if projection is not None:
                projection.register_forward_hook(self.projection_hook(layer, name))

    def projection_hook(self, layer, name):
        def hook(module, args, output):
            if not args or args[0].shape[0] != 1 or not self.marker.exists():
                return
            key = (int(self.marker.read_text()), layer, name)
            if key in self.observed:
                return
            self.observed.add(key)
            ref = output[0] if isinstance(output, tuple) else output
            for n, pos in PROJECTION_ROWS:
                # Use forward directly to avoid invoking our own hook.
                x = args[0]
                rows = (-x).expand(n, -1).contiguous().clone()
                rows[pos:pos+1].copy_(x)
                result = module.forward(rows)
                value = result[0] if isinstance(result, tuple) else result
                self.emit(key, n, pos, output=compare(ref, value[pos:pos+1]))
        return hook

    def emit(self, key, width, pos, **metrics):
        data = dict(rank=self.rank, record=key[0], layer=key[1], stage=key[2],
                    width=width, position=pos, **metrics)
        print(json.dumps(data, allow_nan=False), file=self.log)

    def chunk(self, key, op, params):
        ref, state = op(**params)
        length = params["q"].shape[1]
        if params["initial_state"].shape[0] != 1 or length < 2:
            raise ValueError("expected a single prefill")
        device = params["q"].device
        extra = min(length, 65)
        for n, pos in CASES:
            trial = dict(params)
            lengths = [length if i == pos else extra for i in range(n)]
            cu = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0, dtype=torch.int32)
            for k in ("q", "k", "v", "g", "beta"):
                trial[k] = stack(params[k], n, pos, 1, extra)
            trial["cu_seqlens"] = cu.to(device)
            trial["prebuilt_meta"] = _build_non_spec_chunked_prefill_metadata(self, cu, device)
            trial["initial_state"] = params["initial_state"].repeat(n, 1, 1, 1)
            result, final = op(**trial)
            start = pos * extra
            self.emit(key, n, pos, tokens=length,
                      output=compare(ref, result[:, start:start+length]),
                      state=compare(state, final[pos:pos+1]))
        return ref, state

    def recurrent(self, key, op, params):
        idx = params["ssm_state_indices"].reshape(-1).long()
        if len(idx) != 1 or params["query"].shape[0] != 1:
            raise ValueError("expected one decoding token")
        # Gather only the active row before the real, in-place update.
        before = params["state"].index_select(0, idx)
        ref = op(**params)
        after = params["state"].index_select(0, idx)
        for n, pos in CASES:
            trial = dict(params)
            for k in ("query", "key", "value", "g", "beta"):
                trial[k] = stack(params[k], n, pos, 0, 1)
            trial["value"].neg_()
            trial["value"][pos:pos+1].copy_(params["value"])
            trial["state"] = before.repeat(n, 1, 1, 1)
            lengths = params["actual_seq_lengths"]
            trial["actual_seq_lengths"] = lengths.new_tensor([0] + [1] * n)
            indices = params["ssm_state_indices"]
            trial["ssm_state_indices"] = torch.arange(n, dtype=indices.dtype, device=indices.device)
            result = op(**trial)
            self.emit(key, n, pos, tokens=1, output=compare(ref, result[pos:pos+1]),
                      state=compare(after, trial["state"][pos:pos+1]))
        return ref
