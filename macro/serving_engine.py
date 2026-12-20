"""Shared engine metadata for matched serving replays."""

GQA_NZ_LAYOUT = "gqa-bf16-nz16"
QWEN3_NZ_WORKER = "superload.integrations.qwen3_nz.NZWorker"
QWEN3_NZ_GRAPH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128)


def resolved_engine_config(config):
    scheduler = config.scheduler_config.get_scheduler_cls()
    return {
        "model": config.model_config.model,
        "dtype": str(config.model_config.dtype),
        "max_model_len": config.model_config.max_model_len,
        "max_num_seqs": config.scheduler_config.max_num_seqs,
        "max_num_batched_tokens": config.scheduler_config.max_num_batched_tokens,
        "async_scheduling": config.scheduler_config.async_scheduling,
        "block_size": config.cache_config.block_size,
        "enable_prefix_caching": config.cache_config.enable_prefix_caching,
        "kv_cache_memory_bytes": config.cache_config.kv_cache_memory_bytes,
        "cudagraph_mode": str(config.compilation_config.cudagraph_mode),
        "cudagraph_capture_sizes": config.compilation_config.cudagraph_capture_sizes,
        "additional_config": config.additional_config,
        "kv_load_failure_policy": config.kv_transfer_config.kv_load_failure_policy,
        "scheduler": f"{scheduler.__module__}.{scheduler.__name__}",
    }
