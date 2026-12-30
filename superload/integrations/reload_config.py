"""Shared JSON configuration for the single-device SuperLoad reload path."""

from ..runtime import ReadChunkPolicy


RELOAD_OPTION_NAMES = frozenset({
    "io", "policy", "read_workers", "host_cache_pages", "host_pool_pages", "chunk_pages", "buffer_count",
    "short_pages", "priority_burst", "max_requests", "first_chunk_pages", "tail_chunk_pages",
    "buffer_pages", "short_chunk_pages", "min_chunk_pages", "contended_chunk_pages",
    "coalesce_scattered", "device_scatter_library", "device_scatter_pages", "pinned_bounce_pages",
    "cached_pages", "parity_pairs", "anchor_ttl_ms", "parity_xor", "parity_reuse_staging",
    "parity_keep_for_pending", "pinned", "track_overlap", "device_scatter_async", "register_staging",
    "byte_staging", "share_reads", "share_h2d", "read_chunk_policy",
})

# Native NZ prepares these from the snapshot layout before registering KV caches.
_STRIPE_OPTIONS = {"stripe_path", "stripe_bytes", "nz_page"}


def reload_scheduler_options(options):
    settings = {"io": "direct", "chunk_pages": 2}
    settings.update({key: value for key, value in options.items()
                     if key in RELOAD_OPTION_NAMES or key in _STRIPE_OPTIONS})
    if settings.get("read_chunk_policy") is not None:
        policy = ReadChunkPolicy.from_config(settings["read_chunk_policy"])
        settings["read_chunk_policy"] = policy
        settings.setdefault("read_workers", policy.read_workers)
        settings["chunk_pages"] = options.get("chunk_pages", policy.candidates[-1])
        policy.validate_scheduler(
            settings.get("policy", "superload"), settings.get("read_workers", 1),
            settings["chunk_pages"],
            (settings.get(key) for key in ("min_chunk_pages", "contended_chunk_pages",
                                           "first_chunk_pages", "tail_chunk_pages")),
        )
    return settings
