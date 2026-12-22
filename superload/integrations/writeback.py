"""One bounded host batch per TP worker. No device pointer leaves the caller."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns

from .dynamic import payload_bytes
from .hybrid import PAGE


class SnapshotWriter:
    """Stage synchronously, overlap only the filesystem work with inference.

    Reservations are made by the scheduler on both ranks together. A local worker
    must never independently drop or reorder items when a disk is slow.
    """

    def __init__(self, store, pages):
        if pages <= 0:
            raise ValueError("expected a positive staging budget")
        self.store = store
        self.pages = pages
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="superload-write")
        self.pending = None
        self.closed = False

    def stage(self, batch, download):
        if self.closed or self.pending is not None:
            raise RuntimeError("writer closed or already has an outstanding batch")
        if not batch or sum(entry.blocks for entry, _ in batch) > self.pages:
            raise ValueError("empty or oversized asynchronous batch")
        staged = []
        for entry, transfer in batch:
            start = perf_counter_ns()
            # Materialize before returning to vLLM. It can recycle GDN and KV
            # blocks immediately after this hook, even on request cancellation.
            parts = tuple(bytes(part) for part in download(transfer))
            if sum(map(len, parts)) != payload_bytes(entry.tokens):
                raise ValueError("incorrect staged snapshot length")
            staged.append((entry, transfer.request_id, parts, start, perf_counter_ns()))
        self.pending = self.executor.submit(self._persist, staged)

    def _persist(self, staged):
        completed = []
        for entry, request_id, parts, start, copied in staged:
            submitted = perf_counter_ns()
            self.store.write(entry, parts)
            end = perf_counter_ns()
            completed.append((entry, dict(
                event="write", request_id=request_id, tokens=entry.tokens,
                snapshot_page=entry.first_page,
                bytes=entry.blocks * PAGE, payload_bytes=payload_bytes(entry.tokens),
                stage_ms=(copied - start) / 1e6, queue_ms=(submitted - copied) / 1e6,
                persist_ms=(end - submitted) / 1e6, write_ms=(end - start) / 1e6)))
        staged.clear()
        return completed

    def poll(self):
        if self.pending is None or not self.pending.done():
            return None
        # A failed future remains outstanding. Never acknowledge a partial batch.
        result = self.pending.result()
        self.pending = None
        return result

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.executor.shutdown(wait=True)
        if self.pending is not None:
            self.pending.result()
            self.pending = None
