"""Expose complete Qwen3 NZ pages to LMCache's existing block transfer path."""

from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector


class Qwen3NZLMCacheConnector(LMCacheMPConnector):
    def register_kv_caches(self, kv_caches):
        if self._save_unfull_chunk or self._vllm_config.cache_config.block_size != 128:
            raise ValueError("Qwen3 NZ transfer requires 128-token whole-page objects")
        spec = self._kv_cache_config.kv_cache_groups[0].kv_cache_spec
        heads, head_size = spec.num_kv_heads, spec.head_size
        packed_shape = (heads * head_size // 16, 128, 16)
        pages = {}
        for name, pair in kv_caches.items():
            if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                    or any(tuple(plane.shape[1:]) != packed_shape or not plane.is_contiguous()
                           for plane in pair)):
                raise ValueError(f"Unexpected Qwen3 NZ page geometry for {name}")
            # The registration view gives the transfer API its usual token axis.
            # Every transfer starts on a 128-token boundary and copies complete pages.
            pages[name] = tuple(plane.view(-1, 128, heads, head_size) for plane in pair)
        return super().register_kv_caches(pages)
