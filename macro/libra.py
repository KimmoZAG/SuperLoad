"""Shared wiring for the Libra serving and mixed-batch micro tests."""

from math import isfinite

from superload.schemes.libra import DEFAULT_TBT_MS


def add_arguments(parser):
    parser.add_argument("--libra-tbt-ms", type=positive_ms, default=DEFAULT_TBT_MS,
                        help="Libra target time between generated tokens in milliseconds")
    parser.add_argument("--libra-batch-stats", action="store_true",
                        help="record Libra per-step batch composition and latency")


def positive_ms(text):
    value = float(text)
    if not isfinite(value) or value <= 0:
        raise ValueError("expected a positive, finite latency")
    return value


def scheduler_args(target_ms, batch_stats=None):
    config = {"target_tbt_ms": target_ms}
    if batch_stats is not None:
        if batch_stats.exists():
            raise FileExistsError(batch_stats)
        config["batch_stats"] = str(batch_stats.resolve())
    return {
        "scheduler_cls": "superload.integrations.libra_vllm.LibraScheduler",
        "async_scheduling": False,
        "enable_chunked_prefill": True,
        "additional_config": {"superload_libra": config},
    }
