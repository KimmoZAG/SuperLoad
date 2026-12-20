"""First-row digests for the first two decode steps of isolated TP2 waves."""

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from vllm_ascend.worker.worker import NPUWorker


class PathWorker(NPUWorker):
    """Diagnostic worker only. Require a drained eager server and no other traffic."""

    def load_model(self):
        super().load_model()
        base = Path(os.environ["SUPERLOAD_PROBE_PATH"])
        self.marker = base.with_suffix(".record")
        self.log = base.with_suffix(f".path{self.rank}.jsonl").open("x", encoding="utf-8", buffering=1)
        self.wave = None
        self.snapshot = None
        for name, block in self.model_runner.get_model().named_modules():
            if ".layers." not in name or not name.split(".layers.")[-1].isdigit():
                continue
            i = int(name.rsplit(".", 1)[1])
            if i == 0:
                block.input_layernorm.register_forward_pre_hook(self.begin)
            if i == 39:
                block.mlp.register_forward_hook(self.finish)
            if i < 39:
                block.mlp.register_forward_hook(self.tap(i, "mlp"))
            if i < 4:
                block.input_layernorm.register_forward_hook(self.tap(i, "input_norm"))
                block.post_attention_layernorm.register_forward_hook(self.tap(i, "post_norm"))
                block.mlp.gate.register_forward_hook(self.tap(i, "router"))
                if hasattr(block, "linear_attn"):
                    self.linear(block.linear_attn, i)

    def begin(self, module, args):
        self.snapshot = None
        if not self.marker.exists():
            return
        wave = self.marker.read_text()
        if wave != self.wave:
            self.wave = wave
            self.iteration = 0
        self.iteration += 1
        if self.iteration in (2, 3):
            batch = self.model_runner.input_batch
            self.snapshot = dict(rank=self.rank, wave=wave, token=self.iteration,
                                 requests=list(batch.req_ids), rows=args[0].shape[0], stages={})

    def capture(self, layer, name, tensor):
        if self.snapshot is None:
            return
        if isinstance(tensor, tuple):
            tensor = tensor[0]
        row = tensor[0].detach().contiguous().cpu()
        if not torch.isfinite(row).all():
            raise ValueError("non-finite row")
        digest = hashlib.sha256(row.view(torch.uint8).numpy().tobytes()).hexdigest()
        stages = self.snapshot["stages"]
        key = f"{layer}.{name}"
        if key in stages:
            raise ValueError("duplicate stage")
        stages[key] = [str(row.dtype), list(row.shape), digest]

    def tap(self, layer, name):
        def hook(module, args, output):
            self.capture(layer, name, output)
        return hook

    def finish(self, module, args, output):
        if self.snapshot is not None:
            self.capture(39, "mlp", output)
            print(json.dumps(self.snapshot), file=self.log)
            self.snapshot = None

    def linear(self, mod, layer):
        for name in ("in_proj_qkvz", "in_proj_ba", "out_proj"):
            getattr(mod, name).register_forward_hook(self.tap(layer, name))
        original = mod._forward_core

        def core(*args, **kwargs):
            if self.snapshot is None:
                return original(*args, **kwargs)
            ops = torch.ops._C_ascend
            conv = ops.npu_causal_conv1d_custom
            update = ops.npu_recurrent_gated_delta_rule

            def convolution(out, x, weights, **kw):
                self.snapshot["conv_mode"] = kw["run_mode"]
                self.capture(layer, "conv_input", x)
                result = conv(out, x, weights, **kw)
                self.capture(layer, "conv_output", out)
                return result

            def recurrent(**kw):
                for name in ("query", "key", "value", "g", "beta"):
                    self.capture(layer, name, kw[name])
                result = update(**kw)
                self.capture(layer, "recurrent", result)
                return result

            with patch.object(ops, "npu_causal_conv1d_custom", convolution), \
                    patch.object(ops, "npu_recurrent_gated_delta_rule", recurrent):
                return original(*args, **kwargs)
        mod._forward_core = core
