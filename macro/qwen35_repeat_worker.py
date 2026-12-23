"""Eager TP2 diagnostic. Observe live selectors and the MoE reduction boundary."""

import hashlib
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from vllm_ascend.worker.worker import NPUWorker


class RepeatWorker(NPUWorker):
    """Only for isolated eager runs without concurrent clients or speculative decode."""

    def load_model(self):
        super().load_model()
        prefix = Path(os.environ["SUPERLOAD_PROBE_PATH"])
        self.marker = prefix.with_suffix(".record")
        self.log = prefix.with_suffix(f".repeat{self.rank}.jsonl").open("x", buffering=1)
        self.wave = self.capture = None
        self.selectors = [mod for name, mod in list(sys.modules.items())
                          if name.startswith("vllm_ascend.ops.fused_moe.fused_moe")
                          and callable(getattr(mod, "select_experts", None))]
        layers = set()
        for name, block in self.model_runner.get_model().named_modules():
            if ".layers." not in name or not name.rsplit(".", 1)[-1].isdigit():
                continue
            layer = int(name.rsplit(".", 1)[-1])
            if layer in layers:
                raise ValueError("duplicate decoder layer")
            layers.add(layer)
            if layer == 0:
                block.input_layernorm.register_forward_pre_hook(self.begin)
            block.mlp.forward = self.observe(block.mlp.forward, layer)
            if layer == 39:
                block.mlp.register_forward_hook(self.finish)
        if layers != set(range(40)) or not self.selectors:
            raise ValueError("unsupported Qwen3.5 MoE layout")

    def begin(self, module, args):
        self.capture = None
        if not self.marker.exists():
            return
        wave = self.marker.read_text(encoding="utf-8")
        requests = list(self.model_runner.input_batch.req_ids)
        if wave != self.wave:
            self.wave = wave
            self.target = requests[0]
            self.token = 1
            return
        if self.target not in requests:
            return
        if requests[0] != self.target:
            raise ValueError("expected leading decode row")
        self.token += 1
        self.capture = dict(wave=wave, token=self.token, rank=self.rank,
                            requests=requests, rows=args[0].shape[0])
        self.samples = {}

    def keep(self, key, tensor):
        if key in self.samples or tensor.ndim != 2 or tensor.shape[0] != self.capture["rows"]:
            raise ValueError(f"invalid or duplicate probe at {key}")
        # Some reductions can modify their inputs. Copy before handing them back.
        self.samples[key] = tensor[0].detach().clone().contiguous()

    def observe(self, forward, layer):
        def wrapped(*args, **kwargs):
            if self.capture is None:
                return forward(*args, **kwargs)
            prefix = str(layer) + "."
            self.keep(prefix + "input", args[0] if args else kwargs["hidden_states"])

            def watch(original):
                def select(*a, **kw):
                    weights, ids = original(*a, **kw)
                    self.keep(prefix + "ids", ids)
                    self.keep(prefix + "weights", weights)
                    return weights, ids
                return select

            ops = torch.ops.vllm
            original_reduce = ops.maybe_all_reduce_tensor_model_parallel

            def reduce(states, *a, **kw):
                self.keep(prefix + "partial", states)
                result = original_reduce(states, *a, **kw)
                self.keep(prefix + "reduced", result)
                return result

            with ExitStack() as stack:
                for mod in self.selectors:
                    stack.enter_context(patch.object(mod, "select_experts", watch(mod.select_experts)))
                stack.enter_context(patch.object(ops, "maybe_all_reduce_tensor_model_parallel", reduce))
                return forward(*args, **kwargs)
        return wrapped

    def finish(self, module, args, output):
        if self.capture is None:
            return
        # Group transfers at the end of a step. Only equality digests leave the worker.
        raw = torch.cat([x.view(torch.uint8) for x in self.samples.values()]).cpu().numpy().tobytes()
        offset = 0
        stages = {}
        for key, row in self.samples.items():
            count = row.numel() * row.element_size()
            part = raw[offset:offset + count]
            stages[key] = hashlib.sha256(part).hexdigest()
            if key.endswith(".ids"):
                if row.numel() != 8 or count not in (32, 64):
                    raise ValueError("unexpected expert selection width")
                width = count // 8
                values = sorted(part[i:i + width] for i in range(0, count, width))
                stages[key[:-3] + "set"] = hashlib.sha256(b"".join(values)).hexdigest()
            offset += count
        print(json.dumps(dict(**self.capture, stages=stages)), file=self.log)
        self.capture = self.samples = None
