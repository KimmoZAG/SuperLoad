"""Replay the first projection at the row counts observed during mixed prefill."""

import json
import os
from pathlib import Path

from macro.qwen35_gdn_worker import compare
from macro.qwen35_path_worker import PathWorker

WIDTHS = (1, 2, 8, 64, 70, 71, 72, 128, 256, 512, 768, 880, 884, 885, 886, 887, 888, 896, 1024)


class WidthWorker(PathWorker):
    """Do not change the serving result. Record both the real row and shadow runs."""

    def load_model(self):
        super().load_model()
        base = Path(os.environ["SUPERLOAD_PROBE_PATH"])
        self.grid = base.with_suffix(f".width{self.rank}.jsonl").open("x", encoding="utf-8", buffering=1)
        for name, block in self.model_runner.get_model().named_modules():
            if name.endswith(".layers.0"):
                block.linear_attn.in_proj_qkvz.register_forward_hook(self.measure)
            if name.endswith(".layers.2"):
                mlp = block.mlp
                for part in ("shared_expert_gate", "shared_expert", "experts"):
                    module = getattr(mlp, part, None)
                    if module is not None:
                        module.register_forward_hook(self.tap(2, part))
                shared = getattr(mlp, "shared_expert", None)
                if shared is not None:
                    for part in ("gate_up_proj", "down_proj"):
                        getattr(shared, part).register_forward_hook(self.tap(2, part))

    def measure(self, module, args, output):
        if self.snapshot is None or self.snapshot["token"] != 2:
            return
        x = args[0][:1].contiguous().clone()

        def project(t):
            result = module.forward(t)
            return (result[0] if isinstance(result, tuple) else result)[:1].clone()

        ref = project(x)
        actual = (output[0] if isinstance(output, tuple) else output)[:1]
        cases = {}
        for width in WIDTHS:
            batch = (-x).expand(width, -1).contiguous().clone()
            batch[:1].copy_(x)
            cases[width] = compare(ref, project(batch))
        event = dict(rank=self.rank, wave=self.wave, rows=args[0].shape[0],
                     live=compare(ref, actual), cases=cases)
        print(json.dumps(event, allow_nan=False), file=self.grid)
