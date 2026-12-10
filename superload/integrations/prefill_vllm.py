"""Group near-capacity prefills while continuing to schedule active decodes."""

from time import monotonic_ns

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from ..cli import write_json
from .early_vllm import EarlyCompletionScheduler


class _PrefillCoalescing:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        options = self.vllm_config.kv_transfer_config.kv_connector_extra_config
        self._prefill_hold_ns = options["prefill_coalesce_ms"] * 1_000_000
        self._prefill_group_size = options.get("prefill_coalesce_seqs", 2)
        self._prefill_deadline_ns = None
        self._held_decode_steps = 0
        self._paired_prefill_steps = 0
        stats_path = options.get("stats_path")
        self._prefill_stats_path = f"{stats_path}.prefill.json" if stats_path else None

    def schedule(self):
        capacity = self.max_num_running_reqs
        running = len(self.running)
        ready = len(self.waiting) + len(self.finished_recving_kv_req_ids)
        vacancies = capacity - running
        group_size = min(ready, self._prefill_group_size)
        if (not running or not 0 < vacancies < group_size
                or any(request.num_computed_tokens - request.num_output_placeholders < request.num_prompt_tokens
                       for request in self.running)):
            deadline = self._prefill_deadline_ns
            self._prefill_deadline_ns = None
            released_for_pairing = (deadline is not None and vacancies >= 2
                                    and monotonic_ns() < deadline)
            step = super().schedule()
            if released_for_pairing:
                prefills = len(step.scheduled_new_reqs) + len(step.scheduled_cached_reqs.resumed_req_ids)
                self._paired_prefill_steps += prefills >= 2
            return step

        now = monotonic_ns()
        if self._prefill_deadline_ns is None:
            self._prefill_deadline_ns = now + self._prefill_hold_ns
        if now >= self._prefill_deadline_ns:
            return super().schedule()

        # Keep scheduling decode while the waiting prefills accumulate vacancies.
        self._held_decode_steps += 1
        self.max_num_running_reqs = running
        try:
            return super().schedule()
        finally:
            self.max_num_running_reqs = capacity

    def shutdown(self):
        super().shutdown()
        if self._prefill_stats_path:
            write_json({"held_decode_steps": self._held_decode_steps,
                        "paired_prefill_steps_after_hold": self._paired_prefill_steps}, self._prefill_stats_path)


class PrefillCoalescingScheduler(_PrefillCoalescing, Scheduler):
    pass


class AsyncPrefillCoalescingScheduler(_PrefillCoalescing, AsyncScheduler):
    pass


class EarlyPrefillCoalescingScheduler(_PrefillCoalescing, EarlyCompletionScheduler):
    pass
