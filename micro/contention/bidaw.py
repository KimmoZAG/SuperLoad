"""Verify Bidaw's three serving mechanisms with actual file I/O and device copies."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from superload import Ascend, CPU
from superload.benchmark.bidaw import seed_answer_history
from superload.benchmark.prefix import CORPUS_SEED
from superload.cli import write_json
from superload.dataset.corpus import page_bytes
from superload.dataset.prefix import GEOMETRY
from superload.hardware.preflight import require_idle
from superload.integrations.bidaw import BidawDevice, BidawHost


PAGE_BYTES = GEOMETRY.page_bytes


class DelayedReadHost(BidawHost):
    """Hold one SSD request in flight until the hot request has copied."""

    def __init__(self, io):
        super().__init__(PAGE_BYTES, 2, 3, io)
        self.cold_started = Event()
        self.continue_cold = Event()

    def _prefetch(self, job):
        if job.request_id == "cold-large":
            self.cold_started.set()
            if not self.continue_cold.wait(timeout=15):
                raise TimeoutError("the resident request did not finish while SSD I/O was held")
        return super()._prefetch(job)


def prepare(host, path, request_id, first, count=1, *, session=None):
    keys = tuple(f"page-{page}".encode() for page in range(first, first + count))
    return host.prepare(request_id, session or request_id, 0, path, first, keys)


def copy_and_verify(host, loader, device, destination, job, *, retain=True):
    if job.future is not None:
        job.future.result(timeout=15)
        host.poll()
    spans = tuple(((destination + i * PAGE_BYTES, PAGE_BYTES),) for i in range(len(job.keys)))
    result = loader.submit(host.transfer(job), spans).result(timeout=15)
    for i in range(len(job.keys)):
        expected = page_bytes(CORPUS_SEED, job.first_page + i, PAGE_BYTES)
        if device.download(destination + i * PAGE_BYTES, PAGE_BYTES) != expected:
            raise RuntimeError(f"Bidaw device readback failed for {job.request_id}, page {i}")
    host.release(job.request_id, retain=retain)
    return {"verified_device_bytes": result.bytes_copied, "read_calls": result.read_calls,
            "storage_bytes": result.storage_bytes, "cached_pages": result.cached_pages}


def check_queues(path, device, destination, io):
    with ExitStack() as stack:
        host = DelayedReadHost(io)
        stack.callback(host.close)
        loader = BidawDevice(device, PAGE_BYTES)
        stack.callback(loader.close)
        stack.callback(host.continue_cold.set)

        def finish(job, **kwargs):
            return copy_and_verify(host, loader, device, destination, job, **kwargs)

        warm = prepare(host, path, "warm", 0, session="resident")
        host.dispatch(now=1)
        rows = {"warm": finish(warm)}

        large = prepare(host, path, "cold-large", 1, 3)
        small = prepare(host, path, "cold-small", 4)
        host.dispatch(now=1)
        if small.future is None or large.future is not None:
            raise RuntimeError("Disk-HRRN should issue the one-page SSD read first at equal waiting times")
        rows["cold-small"] = finish(small)

        host.dispatch(now=1)
        if not host.cold_started.wait(timeout=15):
            raise RuntimeError("the three-page SSD read did not start")
        hot = prepare(host, path, "hot", 0, session="resident")
        if not hot.ready_ns or large.future.done():
            raise RuntimeError("the resident request should be ready while the SSD request is in flight")
        rows["hot"] = finish(hot)
        if rows["hot"]["storage_bytes"] or large.future.done():
            raise RuntimeError("the host-memory hit did not bypass the SSD request")
        host.continue_cold.set()
        rows["cold-large"] = finish(large)
        return {"ssd_dispatch_order": ["cold-small", "cold-large"],
                "device_completion_order": ["cold-small", "hot", "cold-large"], "requests": rows}


def check_eviction(path, device, destination, io, *, long_answer):
    with ExitStack() as stack:
        host = BidawHost(PAGE_BYTES, 2, 3, io)
        stack.callback(host.close)
        loader = BidawDevice(device, PAGE_BYTES)
        stack.callback(loader.close)
        predictor = host.predictor
        seed_answer_history(predictor)

        def finish(job, *, retain=True):
            host.dispatch(now=1)
            return copy_and_verify(host, loader, device, destination, job, retain=retain)

        sessions = ("a", "b")
        for page, session in enumerate(sessions):
            finish(prepare(host, path, f"warm-{session}", page, session=session))
        lengths = {session: 200 if session == long_answer else 2 for session in sessions}
        for session, tokens in lengths.items():
            predictor.answered(session, tokens)
        scores = {session: predictor.potential(session) for session in sessions}
        finish(prepare(host, path, "pressure", 2))

        probes = {session: finish(prepare(host, path, f"check-{session}", page, session=session), retain=False)
                  for page, session in enumerate(sessions)}
        if host.evictions != 1 or any(row["cached_pages"] != (session != long_answer)
                                     for session, row in probes.items()):
            raise RuntimeError("changing only the answer length should change which session is evicted")
        return {"answer_tokens": lengths, "predicted_hit": scores, "evicted_session": long_answer, "probes": probes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu or an Ascend logical device number")
    parser.add_argument("--io", choices=("buffered", "direct"), default="buffered")
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.corpus_root.mkdir(parents=True, exist_ok=True)
    if args.device != "cpu":
        preflight = args.output.with_name(args.output.stem + "-preflight")
        preflight.mkdir(parents=True, exist_ok=True)
        require_idle(preflight)
    with TemporaryDirectory(prefix="bidaw-", dir=args.corpus_root) as directory:
        path = Path(directory) / "page-first.bin"
        with path.open("wb") as corpus:
            for page in range(5):
                corpus.write(page_bytes(CORPUS_SEED, page, PAGE_BYTES))
        backend = CPU() if args.device == "cpu" else Ascend(int(args.device))
        if args.device != "cpu":
            require_idle(preflight)
        with backend as device, device.allocate(3 * PAGE_BYTES) as destination:
            queues = check_queues(path, device, destination, args.io)
            eviction = [check_eviction(path, device, destination, args.io, long_answer=session)
                        for session in ("a", "b")]
    write_json({"device": args.device, "io": args.io, "page_bytes": PAGE_BYTES,
                "queues": queues, "eviction": eviction}, args.output)


if __name__ == "__main__":
    main()
