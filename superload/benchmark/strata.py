"""Exercise Strata's tier controller and layer transfers on the Micro replay."""

from collections import deque
from contextlib import ExitStack
from time import perf_counter_ns, sleep

from ..integrations.strata_cache import FilePage, Prefill, StrataHost, form_batch
from ..integrations.strata_transfer import StrataDevice


def measure_pair(path, jobs, start, host, loader, geometry):
    plane_bytes = geometry.plane_bytes
    page_bytes = geometry.page_bytes
    incoming = deque(jobs)
    waiting = {}
    active = None
    rows = {}

    while incoming or waiting or active is not None:
        now = perf_counter_ns()
        while incoming and incoming[0].arrival <= now:
            job = incoming.popleft()
            job.plane_bytes = plane_bytes
            waiting[job.role] = job
            host.prepare(job.role, (FilePage(page, path, page) for page in job.blocks))
        host.dispatch()

        if active is not None:
            batch, transfers, futures, launched = active
            if all(future.done() for future in futures.values()):
                done = max(future.result() for future in futures.values())
                for job, transfer in zip(batch, transfers):
                    host.release(job.role)
                    requested = len(job.blocks)
                    storage = transfer.counters.get("fetched_pages", 0)
                    rows[job.role] = {
                        "pages": requested,
                        "queue_ms": (launched - job.arrival) / 1e6,
                        "ready_ms": (done - job.arrival) / 1e6,
                        "service_ms": (done - launched) / 1e6,
                        "storage_bytes": storage * page_bytes,
                        "hbm_bytes": requested * page_bytes,
                        "cached_pages": requested - storage,
                        "read_calls": transfer.counters.get("read_calls", 0),
                        "disk_ns": transfer.counters.get("disk_ns", 0),
                        "h2d_ns": done - launched,
                    }
                active = None

        if active is None and waiting:
            resident = {}
            estimates = []
            for role, job in waiting.items():
                pages = host.select(role, policy="wait_complete")
                if pages is not None:
                    resident[role] = pages
                    estimates.append(Prefill(role, frozenset(job.blocks), 0))
            if estimates:
                selected = form_batch(estimates, len(estimates))
                batch = [waiting.pop(item.request_id) for item in selected]
                transfers = [host.claim(job.role, resident[job.role]) for job in batch]
                layers = {}
                for layer in range(geometry.layers):
                    spans = []
                    for job, transfer in zip(batch, transfers):
                        count = len(job.blocks)
                        for plane in (2 * layer, 2 * layer + 1):
                            for position, slot in enumerate(transfer.slots):
                                spans.append((slot * page_bytes + plane * plane_bytes,
                                              job.address + (plane * count + position) * plane_bytes,
                                              plane_bytes))
                    layers[layer] = spans
                launched = perf_counter_ns()
                active = batch, transfers, loader.submit_layers(transfers[0].path, layers), launched
                continue
        if incoming or waiting or active is not None:
            sleep(0.00005)

    return {"requests": rows, "elapsed_ms": (done - start) / 1e6}, jobs


def open_tiers(stack: ExitStack, device, geometry, capacity, io, *, library=None, host_mapping="auto"):
    host = StrataHost(geometry.page_bytes, capacity, io)
    stack.callback(host.close)
    loader = StrataDevice(device, capacity * 2 * geometry.plane_bytes,
                          library=library, host_mapping=host_mapping)
    stack.callback(loader.close)
    return host, loader
