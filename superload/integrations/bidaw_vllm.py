"""Expose vLLM's current device-prefix hits to Bidaw arrival prefetch."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler


class BidawScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.connector.bind_bidaw_prefix_lookup(self._device_prefix_tokens)

    def _device_prefix_tokens(self, request):
        manager = self.kv_cache_manager
        if not manager.enable_caching or request.skip_reading_prefix_cache:
            return 0
        # Observe the cache at arrival without incrementing admission statistics.
        _, tokens = manager.coordinator.find_longest_cache_hit(
            request.block_hashes, request.num_tokens - 1
        )
        return tokens


class AsyncBidawScheduler(BidawScheduler, AsyncScheduler):
    """Pipeline model steps while retaining Bidaw's arrival-time preparation."""
