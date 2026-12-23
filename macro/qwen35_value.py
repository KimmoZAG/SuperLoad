"""Fixed short bursts and sustained demand in three independent LRU partitions."""

from itertools import permutations

from macro.qwen35_pressure import PAIRS, options

# Retain the original physical slot names for page translation and auditing.
SLOTS = {"sync": "baseline", "demand": "measured", "early": "guarded"}


def settings(slot, profile):
    if slot not in SLOTS:
        raise ValueError("unknown slot")
    params = options("queue") | dict(async_reclaim_mib=0, reclaim_low_mib=0)
    if slot != "sync":
        params["reload_profile"] = profile["reload_profile"]
    if slot == "early":
        params["write_profile"] = profile["write_profile"]
    return params


def schedule():
    yield "warmup", "sync", PAIRS[0]
    for pair in PAIRS:
        yield "control", "sync", pair
    order = list(permutations(SLOTS))
    for i in range(24):
        group = PAIRS[i // 2] if i < 8 else (148, 150)
        for slot in order[i % 6]:
            yield ("burst" if i < 8 else "hot"), slot, group if i % 2 == 0 else group[::-1]
    for pair in PAIRS:
        yield "control2", "sync", pair
