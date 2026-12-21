"""Test-only worker for the two earliest differing boundaries in the TP2 trace."""

import json
import os
from pathlib import Path

from vllm_ascend.ops import gdn
from vllm_ascend.worker.worker import NPUWorker

from macro.qwen35_gdn_worker import compare
from macro.qwen35_intervention import MODES, mixed_prefix, replace_decode_projection


class InterventionWorker(NPUWorker):
    def load_model(self):
        super().load_model()
        base = Path(os.environ["SUPERLOAD_PROBE_PATH"])
        self.marker = base.with_suffix(".record")
        self.log = base.with_suffix(f".intervention{self.rank}.jsonl").open("x", encoding="utf-8", buffering=1)
        found = set()
        for name, block in self.model_runner.get_model().named_modules():
            if name.endswith(".layers.0"):
                found.add("qkvz")
                block.linear_attn.in_proj_qkvz.register_forward_hook(
                    self.observe("qkvz", block.linear_attn.prefix))
            if name.endswith(".layers.2"):
                found.add("expert")
                block.mlp.shared_expert.gate_up_proj.register_forward_hook(
                    self.observe("expert", block.linear_attn.prefix))
        if found != {"qkvz", "expert"}:
            raise ValueError("unexpected Qwen3.5 layers")

    def observe(self, stage, prefix):
        def hook(module, args, output):
            if not self.marker.exists():
                return
            settings = json.loads(self.marker.read_text(encoding="utf-8"))
            mode = settings["mode"]
            if mode not in MODES:
                raise ValueError("unknown intervention")
            meta = gdn.get_forward_context().attn_metadata[prefix]
            rows = args[0].shape[0]
            n = mixed_prefix(meta, rows)
            if not n:
                return
            updated, pair = replace_decode_projection(mode, stage, n, module, args, output)
            requests = list(self.model_runner.input_batch.req_ids)
            if len(requests) != n + meta.num_prefills:
                raise ValueError("unexpected input batch")
            event = dict(wave=settings["wave"], mode=mode, stage=stage, rank=self.rank,
                         rows=rows, decodes=n, requests=requests,
                         difference=None if pair is None else compare(*pair))
            print(json.dumps(event, allow_nan=False), file=self.log)
            return updated
        return hook
