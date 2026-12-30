"""Shared wiring for the Strata Macro replays."""

from superload.cli import positive

CONNECTOR_MODULE = "superload.integrations.strata_vllm"


def add_arguments(parser):
    parser.add_argument("--strata-io-only", action="store_true",
                        help="use the Strata I/O path with vLLM's native FIFO scheduling")
    parser.add_argument("--strata-prefetch", choices=("best_effort", "wait_complete", "timeout"),
                        default="wait_complete")
    parser.add_argument("--strata-prefetch-timeout", type=float, default=0.1)
    parser.add_argument("--strata-load-ratio", type=int, default=100)
    parser.add_argument("--strata-delay-tokens", type=int, default=100)
    parser.add_argument("--strata-write-policy", choices=("write_back", "write_through", "write_through_selective"),
                        default="write_through_selective")
    parser.add_argument("--strata-write-threshold", type=positive, default=2,
                        help="minimum prefix accesses before selective write-through backs up a KV page")
    parser.add_argument("--strata-scatter-library", help="legacy option accepted for existing replay commands")
    parser.add_argument("--strata-host-mapping", choices=("auto", "mapped", "staged"), default="auto")


def configuration(args, *, asynchronous=False):
    options = {
        "strata_io_only": args.strata_io_only,
        "strata_prefetch": args.strata_prefetch,
        "strata_prefetch_timeout": args.strata_prefetch_timeout,
        "strata_load_ratio": args.strata_load_ratio,
        "strata_delay_tokens": args.strata_delay_tokens,
        "strata_write_policy": args.strata_write_policy,
        "strata_write_threshold": args.strata_write_threshold,
        "strata_host_mapping": args.strata_host_mapping,
    }
    name = "AsyncStrataScheduler" if asynchronous else "StrataScheduler"
    scheduler = {"scheduler_cls": f"{CONNECTOR_MODULE}.{name}", "async_scheduling": asynchronous}
    return options, scheduler


def attach_strata_load(row, event, page_bytes, *, verify=False):
    blocks = event["blocks"] if event else 0
    row.update(reloaded_blocks=blocks, storage_bytes=0, cached_pages=0, recovered_pages=0, kv_ready_ms=None)
    if not event:
        return
    amount = event["bytes"]
    if amount != blocks * page_bytes:
        raise ValueError(f"incorrect Strata reload bytes for {row['request_id']}")
    if verify and event.get("verified_device_bytes") != amount:
        raise ValueError(f"incorrect Strata HBM warmup readback for {row['request_id']}")
    row.update(kv_ready_ms=event["ready_ms"], **{name: event[name] for name in (
        "storage_bytes", "cached_pages", "recovered_pages", "host_cache_ns", "read_calls", "disk_ns", "upload_ns")})
    row.update(strata_backend=event["strata_backend"], strata_decode_overlap=event["strata_decode_overlap"])
    if row["storage_bytes"] + row["cached_pages"] * page_bytes != amount:
        raise ValueError(f"incorrect Strata cache accounting for {row['request_id']}")
