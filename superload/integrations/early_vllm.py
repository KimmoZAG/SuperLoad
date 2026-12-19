"""Use local device-copy completions before vLLM drains the model output queue."""

from dataclasses import replace

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.request import RequestStatus


class EarlyCompletionScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._early_reported = set()

    def schedule(self):
        early = set()
        for request_id in self.connector.take_early_completions():
            request = self.requests.get(request_id)
            if request is not None and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                early.add(request_id)
        if early:
            self.finished_recving_kv_req_ids.update(early)
            self._early_reported.update(early)
            self.connector.trace_early_completions(early)
        return self._schedule_after_early_completion()

    def _schedule_after_early_completion(self):
        return super().schedule()

    def _update_from_kv_xfer_finished(self, output):
        received = output.finished_recving
        if received and self._early_reported:
            # The normal report can arrive after the next forward or after an abort.
            duplicates = self._early_reported.intersection(received)
            if duplicates:
                self._early_reported.difference_update(duplicates)
                output = replace(output, finished_recving=received - duplicates)
        super()._update_from_kv_xfer_finished(output)
