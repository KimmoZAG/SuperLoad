"""Test-only driver. Switch policy between drained waves in one isolated server."""

import json
from pathlib import Path

from superload.integrations.hybrid_scheduler import SuperLoadHybridScheduler
from superload.integrations.prefill import POLICIES


class MixedReplayScheduler(SuperLoadHybridScheduler):
    """Require a local, operator-controlled policy file. Never use with live traffic."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.connector.dynamic.writable:
            raise ValueError("replay needs a sealed read-only store")
        path = Path(self.connector.options["stats_path"])
        self.policy_path = path.with_suffix(".policy")
        self.trace = path.with_suffix(".steps.jsonl").open("x", encoding="utf-8", buffering=1)
        self.step_number = 0

    def add_request(self, request):
        selected = self.policy_path.read_text(encoding="utf-8").strip()
        if selected not in POLICIES:
            raise ValueError("unknown policy")
        if self.connector.prefill_policy != selected:
            if self.requests or self.connector.budget.pages:
                raise RuntimeError("switch only after draining all requests")
            self.connector.prefill_policy = selected
        return super().add_request(request)

    def _update_after_schedule(self, scheduler_output):
        # Capture accepted tokens before vLLM advances num_computed_tokens.
        prompts = []
        counts = scheduler_output.num_scheduled_tokens
        for rid, count in counts.items():
            req = self.requests[rid]
            if req.num_computed_tokens < req.num_prompt_tokens:
                prompts.append([rid, req.num_computed_tokens, count])
        if prompts:
            print(json.dumps(dict(step=self.step_number, policy=self.connector.prefill_policy,
                                  prefill=prompts, decodes=len(counts) - len(prompts))),
                  file=self.trace)
        self.step_number += 1
        return super()._update_after_schedule(scheduler_output)
