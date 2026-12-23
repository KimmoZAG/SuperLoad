"""Fixed arms and balanced pairs for the Qwen3.5-35B-A3B storage pressure diagnostic."""

from dataclasses import replace

CAPACITY = 320
ARMS = ("append", "sync", "demand", "early", "queue", "touch")
LONG = (137, 148, 150, 154, 161, 174, 178, 192)
PAIRS = tuple(zip(LONG[::2], LONG[1::2]))


def options(name):
    if name not in ARMS:
        raise ValueError("unknown pressure arm")
    return dict(
        dynamic_store_mib=CAPACITY,
        eviction="append" if name == "append" else "lru",
        admission="second_touch" if name == "touch" else "adaptive",
        async_reclaim_mib=142 if name in ("demand", "early", "queue") else 0,
        reclaim_low_mib=91 if name in ("early", "queue") else 0,
        reload_policy="queued_cost" if name == "queue" else "cost",
        **({"reload_max_pending_mib": 162} if name == "queue" else {}),
    )


def translate(entry, name, *, inverse=False):
    """Local scheduler offsets and disjoint physical offsets in the worker file."""
    base = ARMS.index(name) * CAPACITY
    page = entry.first_page - base if inverse else entry.first_page
    blocks = (entry.tokens * 10240 + 30 * (1048576 + 24576) + 1048575) // 1048576
    if entry.tokens <= 0 or page < 0 or page + blocks > CAPACITY:
        raise ValueError("snapshot outside its pressure partition")
    return replace(entry, first_page=page if inverse else page + base)


def order(wave):
    return tuple(ARMS[(i + wave) % 6] for i in (0, 1, 5, 2, 4, 3))


def paired():
    # The fourth pair is still hot after the first twelve waves. Return to
    # the three earlier pairs so every arm sees exactly 18 scored waves.
    for pair in PAIRS:
        yield "cold", pair
        yield "repeat", pair
        yield "reverse", pair[::-1]
    for pair in PAIRS[:3]:
        yield "return", pair
        yield "again", pair[::-1]


def schedule():
    yield "warmup", "append", PAIRS[0]
    for pair in PAIRS:
        yield "control", "append", pair
    for wave, (phase, pair) in enumerate(paired()):
        for arm in order(wave):
            yield phase, arm, pair
    for pair in PAIRS:
        yield "control2", "append", pair
