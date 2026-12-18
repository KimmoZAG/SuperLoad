"""Optional prefill split for vLLM 0.23 Ascend TP2 hybrid snapshots."""

from vllm.v1.core.sched.scheduler import Scheduler

from .dynamic import BLOCK, eligible


class SuperLoadHybridScheduler(Scheduler):
    def add_request(self, request):
        # Queue insertion occurs once. Retrying a scheduling decision is not reuse.
        if (getattr(self.connector, "mode", None) == "dynamic"
                and self.connector.index.history is not None and not request.resumable
                and request.request_id not in self.requests and eligible(request)):
            request._superload_reused = self.connector.index.history.observe(request.prompt_token_ids)
        return super().add_request(request)

    def _mamba_block_aligned_split(self, request, num_new_tokens,
                                   num_new_local_computed_tokens=0,
                                   num_external_computed_tokens=0):
        normal = super()._mamba_block_aligned_split(
            request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens)
        if (getattr(self.connector, "mode", None) != "dynamic" or not self.connector.dynamic.may_write(request)
                or (self.connector.dynamic.async_pages and self.connector.index.pending)
                or num_new_local_computed_tokens
                or num_external_computed_tokens or request.num_prompt_tokens >= BLOCK
                or request.num_computed_tokens + normal != request.num_prompt_tokens):
            return normal
        entry = self.connector.index.candidate(request.prompt_token_ids)
        if entry and entry.tokens > request.num_computed_tokens:
            return entry.tokens - request.num_computed_tokens
        return normal
