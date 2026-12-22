"""Test-only digest hooks on the ten full-attention layers. No model edits."""

import hashlib
import json
import os
from pathlib import Path

import torch
from vllm_ascend.worker.worker import NPUWorker


class AttentionWorker(NPUWorker):
    def load_model(self):
        super().load_model()
        base = Path(os.environ["SUPERLOAD_PROBE_PATH"])
        self.marker = base.with_suffix(".record")
        self.log = base.with_suffix(f".attention{self.rank}.jsonl").open("x", buffering=1)
        self.wave = self.event = None
        found = set()
        for name, block in self.model_runner.get_model().named_modules():
            if ".layers." not in name or not name.rsplit(".", 1)[-1].isdigit():
                continue
            layer = int(name.rsplit(".", 1)[-1])
            if layer == 0:
                block.input_layernorm.register_forward_pre_hook(self.begin)
            if layer % 4 != 3:
                continue
            found.add(layer)
            attn = block.self_attn
            attn.qkv_proj.register_forward_pre_hook(self.record(layer, ("input",)))
            attn.attn.register_forward_pre_hook(self.record(layer, ("query", "key", "value")))
            attn.attn.register_forward_hook(self.output(layer, "attention"))
            attn.o_proj.register_forward_pre_hook(self.record(layer, ("gated",)))
            attn.o_proj.register_forward_hook(self.output(layer, "projection"))
            block.mlp.register_forward_pre_hook(self.before_mlp(layer), with_kwargs=True)
        if found != set(range(3, 40, 4)):
            raise ValueError("wrong full-attention layers")

    def begin(self, module, args):
        self.event = None
        if not self.marker.exists():
            return
        wave = self.marker.read_text(encoding="utf-8")
        if wave != self.wave:
            self.wave, self.step = wave, 0
        self.step += 1
        if self.step <= 4:
            self.event = dict(wave=wave, step=self.step, rank=self.rank,
                              rows=args[0].shape[0], requests=list(self.model_runner.input_batch.req_ids),
                              stages={})

    def capture(self, layer, kind, x):
        if self.event is None:
            return
        if self.step <= 2 and kind not in ("key", "value"):
            return
        if x.shape[0] != self.event["rows"]:
            raise ValueError("unexpected input packing")
        # Check the complete prefill K/V streams. On decode the peer is excluded.
        t = x.detach() if self.step <= 2 else x[0].detach()
        data = t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        k = f"{layer}.{kind}"
        if k in self.event["stages"]:
            raise ValueError("duplicate attention event")
        self.event["stages"][k] = hashlib.sha256(data).hexdigest()

    def record(self, layer, kinds):
        def hook(module, args):
            if self.event is not None:
                for i, kind in enumerate(kinds):
                    self.capture(layer, kind, args[i])
        return hook

    def output(self, layer, kind):
        def hook(module, args, output):
            if self.event is not None:
                self.capture(layer, kind, output[0] if isinstance(output, tuple) else output)
        return hook

    def before_mlp(self, layer):
        def hook(module, args, kwargs):
            if self.event is not None:
                self.capture(layer, "mlp", args[0] if args else kwargs["hidden_states"])
                if layer == 39:
                    print(json.dumps(self.event), file=self.log)
                    self.event = None
        return hook
