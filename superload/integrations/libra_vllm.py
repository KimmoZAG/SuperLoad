"""Decode-first mixed batching for the vLLM V1 scheduler."""

import json
from pathlib import Path
from time import perf_counter_ns

from vllm.v1.core.sched.scheduler import Scheduler

from ..schemes.libra import BatchBudget, DEFAULT_TBT_MS


def decode_ready(request):
    return (request.num_output_tokens > 0
            and request.num_computed_tokens == request.num_tokens - 1)


class LibraScheduler(Scheduler):
    """Apply Libra's latency budget before vLLM allocates tokens and KV blocks."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        options = self.vllm_config.additional_config.get("superload_libra", {})
        self._libra_budget = BatchBudget(options.get("target_tbt_ms", DEFAULT_TBT_MS))
        stats = options.get("batch_stats")
        self._libra_stats = Path(stats) if stats else None
        self._libra_batch = None

    def schedule(self):
        # Stable partition: active decode work first, then the existing prefill order.
        self.running.sort(key=lambda request: not decode_ready(request))
        decodes = {request.request_id: request.num_computed_tokens + 1
                   for request in self.running if decode_ready(request)}
        limit = self.max_num_scheduled_tokens
        prefill = self._libra_budget.prefill_tokens(tuple(decodes.values()), limit - len(decodes))
        waiting = len(self.waiting) + len(self.skipped_waiting)
        active_prefills = len(self.running) - len(decodes)
        self.max_num_scheduled_tokens = min(limit, len(decodes) + prefill)
        try:
            output = super().schedule()
        finally:
            self.max_num_scheduled_tokens = limit

        self._libra_batch = None
        if output.total_num_scheduled_tokens:
            scheduled = output.num_scheduled_tokens
            contexts = tuple(context for request, context in decodes.items() if request in scheduled)
            actual_prefill = output.total_num_scheduled_tokens - len(contexts)
            self._libra_batch = (perf_counter_ns(), contexts, actual_prefill, prefill, waiting, active_prefills)
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        batch, self._libra_batch = self._libra_batch, None
        if batch is not None:
            started, contexts, prefill, budget, waiting, active_prefills = batch
            elapsed_ms = (perf_counter_ns() - started) / 1e6
            self._libra_budget.observe(contexts, prefill, elapsed_ms)
            if self._libra_stats is not None:
                sample = {"decode_requests": len(contexts), "decode_context_tokens": sum(contexts),
                          "prefill_tokens": prefill, "prefill_budget_tokens": budget, "step_ms": elapsed_ms,
                          "waiting_requests": waiting, "active_prefills": active_prefills}
                with self._libra_stats.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(sample) + "\n")
        return super().update_from_output(scheduler_output, model_runner_output)
