"""Optional prefill split for vLLM 0.23 Ascend TP2 hybrid snapshots."""

from vllm.v1.core.sched.scheduler import Scheduler

from .dynamic import BLOCK, eligible
from .prefill import PrefillGate


class SuperLoadHybridScheduler(Scheduler):
    _prefill_gate = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self.connector, "pending_prefixes", None) is not None:
            self.connector.bind_prefix_blocks(self._prefix_blocks)

    def _prefix_blocks(self, request, expected_tokens):
        groups, tokens = self.kv_cache_manager.coordinator.find_longest_cache_hit(
            request.block_hashes, request.num_tokens - 1)
        return groups if tokens == expected_tokens else ()

    def _update_waiting_for_remote_kv(self, request):
        success = request.request_id not in self.failed_recving_kv_req_ids
        super()._update_waiting_for_remote_kv(request)
        if getattr(self.connector, "pending_prefixes", None) is not None:
            groups = self.kv_cache_manager.get_blocks(request.request_id).blocks if success else ()
            self.connector.prefix_published(request, groups, success)

    def schedule(self):
        policy = getattr(self.connector, "prefill_policy", "shared")
        if policy == "shared":
            return super().schedule()
        if not self.need_mamba_block_aligned_split:
            raise RuntimeError("SuperLoad prefill policies require aligned Mamba scheduling")
        self._prefill_gate = PrefillGate(policy)
        try:
            return super().schedule()
        finally:
            self._prefill_gate = None

    def add_request(self, request):
        # Queue insertion occurs once. Retrying a scheduling decision is not reuse.
        if (getattr(self.connector, "mode", None) == "dynamic"
                and self.connector.index.history is not None and not request.resumable
                and request.request_id not in self.requests and eligible(request)):
            previous, demand = self.connector.index.history.observe_request(request.prompt_token_ids)
            request._superload_demand = demand
            request._superload_previous = previous
            request._superload_reused = previous > 0
        return super().add_request(request)

    def _mamba_block_aligned_split(self, request, num_new_tokens,
                                   num_new_local_computed_tokens=0,
                                   num_external_computed_tokens=0):
        normal = super()._mamba_block_aligned_split(
            request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens)
        if self._prefill_gate is not None:
            offset = (request.num_computed_tokens + num_new_local_computed_tokens
                      + num_external_computed_tokens)
            restored = num_external_computed_tokens > 0 or (
                request.num_computed_tokens > 0
                and getattr(request, "_superload_restore_epoch", None) == request.num_preemptions
            )
            if not self._prefill_gate.admit(offset, request.num_prompt_tokens, normal,
                                            restored=restored):
                return 0
        if (getattr(self.connector, "mode", None) != "dynamic"
                or not self.connector.dynamic.may_write(request, self.connector.index)
                or (self.connector.dynamic.async_pages and self.connector.index.pending)
                or num_new_local_computed_tokens
                or num_external_computed_tokens or request.num_prompt_tokens >= BLOCK
                or request.num_computed_tokens + normal != request.num_prompt_tokens):
            return normal
        entry = self.connector.index.candidate(request.prompt_token_ids)
        if entry and entry.tokens > request.num_computed_tokens:
            return entry.tokens - request.num_computed_tokens
        return normal
