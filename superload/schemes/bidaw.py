"""Bidaw's Disk-HRRN ordering for requests that need storage reads."""


def disk_priority(wait, blocks):
    # The constant term and fixed bytes per block cancel when comparing priorities.
    return wait / blocks, -blocks


def disk_hrrn(ready, now):
    return max(ready, key=lambda r: disk_priority(now - r.arrival, len(r.blocks)))
