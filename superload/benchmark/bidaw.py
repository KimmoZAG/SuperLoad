"""Run the serving Bidaw host and device queues on paired KV replay plans."""

from concurrent.futures import FIRST_COMPLETED, wait
from time import perf_counter_ns, sleep

from ..integrations.bidaw import BidawDevice, BidawHost
from ..schemes.bidaw import ghost_hits


CACHE_PAGES = 2


def seed_answer_history(predictor):
    """Fit the ghost cache from a fixed, synthetic session history."""
    for i in range(10):
        far, near = f"far-{i}", f"near-{i}"
        predictor.observe(far, 2)
        predictor.answered(far, 200)
        for other in (f"a-{i}", f"b-{i}") * 2:
            predictor.observe(other, 1)
        predictor.observe(far, 2)
        predictor.observe(near, 1)
        predictor.answered(near, 2)
        predictor.observe(near, 1)
    predictor.fitted(ghost_hits(predictor.training_window(), predictor.capacity, predictor.bucket))


def prepare(host, path, request_id, session, arrival_ns, pages):
    keys = tuple(str(page).encode("ascii") for page in pages)
    return host.prepare(request_id, session, arrival_ns / 1e9, path, pages[0], keys, file_pages=pages)


def prewarm(host, path, pair, *, long_answer):
    seed_answer_history(host.predictor)
    # The original pair plans carry page IDs and arrivals. Supply fixed synthetic prior turns.
    for session, page in (("small", pair["small"][0]), ("large", pair["large"][0]),
                          ("background", pair["large"][1])):
        job = prepare(host, path, "warm-" + session, session, perf_counter_ns(), (page,))
        host.dispatch(now=perf_counter_ns() / 1e9)
        job.future.result()
        host.poll()
        host.predictor.answered(session, 200 if session == long_answer else 2)
        host.release(job.request_id)


def measure_pair(jobs, *, start, path, host, loader):
    """Admit scheduled arrivals, then copy only host-ready requests in arrival order."""
    arrivals = list(jobs)
    pending, copying, rows = {}, {}, {}
    last = start
    while arrivals or pending or copying:
        host.poll()
        now = perf_counter_ns()
        while arrivals and arrivals[0].arrival <= now:
            job = arrivals.pop(0)
            pending[job.role] = (job, prepare(host, path, job.role, job.role, job.arrival, job.blocks))
        for role, (job, preparation) in tuple(pending.items()):
            if preparation.error is not None:
                raise preparation.error
            if preparation.ready_ns:
                prepared = host.transfer(preparation)
                size = host.page_bytes
                destinations = tuple(((job.address + i * size, size),) for i in range(len(job.blocks)))
                copying[role] = (job, preparation, loader.submit(prepared, destinations))
                del pending[role]
        for role, (job, preparation, future) in tuple(copying.items()):
            if not future.done():
                continue
            result = future.result()
            first = preparation.disk_start_ns or preparation.ready_ns
            rows[role] = {
                "pages": len(job.blocks), "queue_ms": (first - job.arrival) / 1e6,
                "ready_ms": (result.ready_ns - job.arrival) / 1e6, "service_ms": (result.ready_ns - first) / 1e6,
                "host_ready_ms": (preparation.ready_ns - job.arrival) / 1e6,
                "storage_bytes": result.storage_bytes, "hbm_bytes": result.bytes_copied,
                "cached_pages": result.cached_pages, "recovered_pages": 0, "read_calls": result.read_calls,
                "disk_ns": result.disk_ns, "h2d_ns": result.upload_ns,
            }
            last = max(last, result.ready_ns)
            host.release(role)
            del copying[role]
        host.dispatch(now=perf_counter_ns() / 1e9)
        timeout = max(0, (arrivals[0].arrival - perf_counter_ns()) / 1e9) if arrivals else None
        futures = [item[1].future for item in pending.values() if item[1].future is not None]
        futures.extend(item[2] for item in copying.values())
        if futures:
            wait(futures, timeout=timeout, return_when=FIRST_COMPLETED)
        elif timeout is not None:
            sleep(timeout)
        elif pending:
            raise RuntimeError("Bidaw stalled with unprepared requests")
    return {"requests": rows, "elapsed_ms": (last - start) / 1e6}, jobs
