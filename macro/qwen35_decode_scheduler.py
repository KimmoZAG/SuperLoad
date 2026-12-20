"""Test-only observer for isolated, drained, synchronous Qwen3.5 TP2 runs."""

import json
from pathlib import Path

from superload.integrations.hybrid_scheduler import SuperLoadHybridScheduler


class DecodeTraceScheduler(SuperLoadHybridScheduler):
    """Record accepted token ranges, including pure decode steps."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.connector.dynamic.writable or self.connector.budget is None:
            raise ValueError("require a sealed cost-policy store")
        base = Path(self.connector.options["stats_path"])
        self.choice = base.with_suffix(".policy")
        self.trace = base.with_suffix(".steps.jsonl").open("x", encoding="utf-8", buffering=1)
        self.step_number = 0

    def add_request(self, request):
        choice = self.choice.read_text(encoding="utf-8").strip()
        if choice not in ("single", "shared"):
            raise ValueError("unexpected replay arm")
        if self.connector.prefill_policy != choice:
            if self.requests or self.connector.budget.pages:
                raise RuntimeError("cannot change policy while requests are active")
            self.connector.prefill_policy = choice
        return super().add_request(request)

    def _update_after_schedule(self, scheduler_output):
        counts = scheduler_output.num_scheduled_tokens
        if counts:
            spans = []
            for rid, count in counts.items():
                req = self.requests[rid]
                spans.append([rid, req.num_computed_tokens, count])
            data = dict(step=self.step_number, policy=self.connector.prefill_policy, spans=spans)
            print(json.dumps(data), file=self.trace)
        self.step_number += 1
        return super()._update_after_schedule(scheduler_output)
