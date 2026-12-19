"""Group waiting prefills while leaving room for pure decode graph steps."""

from itertools import islice
from pathlib import Path
from time import monotonic_ns

from vllm.v1.request import RequestStatus

from ..cli import write_json
from .early_vllm import EarlyCompletionScheduler
from .nz_stripes import DEFAULT_NATIVE_PREFILL_HOLD_MS


class DecodeGraphScheduler(EarlyCompletionScheduler):
    """Use the existing KV allocator and order waiting prefills by new page demand."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        options = self.vllm_config.kv_transfer_config.kv_connector_extra_config
        if self.scheduler_config.policy != "fcfs" or len(self.kv_cache_config.kv_cache_groups) != 1:
            raise ValueError("decode graph batching requires one KV group and the FCFS queue")
        self._max_hold_ns = options.get("decode_graph_prefill_hold_ms", DEFAULT_NATIVE_PREFILL_HOLD_MS) * 1_000_000
        self._prefill_deadline = None
        self._backfills_by_head = {}
        self._stats_path = Path(f'{options["stats_path"]}.graph-batches.json')
        self._batch_stats = dict(decode_only_steps=0, mixed_steps=0, prefill_only_steps=0,
                                 held_steps=0, backfills=0, decode_tokens=0, prefill_tokens=0, ready_suffix_bypasses=0)

    def _free_pages(self):
        return self.kv_cache_manager.block_pool.get_num_free_blocks()

    def _prompt_pages(self, request):
        pages = (request.num_tokens + self.block_size - 1) // self.block_size
        manager = self.kv_cache_manager
        if not manager.enable_caching or request.skip_reading_prefix_cache:
            return pages
        # Unreferenced hits are already counted in the free pool. Only
        # actively referenced prefix blocks avoid using a free slot.
        (blocks,), _ = manager.coordinator.find_longest_cache_hit(
            request.block_hashes, request.num_tokens - 1
        )
        return pages - sum(block.ref_cnt > 0 for block in blocks)

    def _ready_short_suffix(self, request, free):
        manager = self.kv_cache_manager
        if not manager.enable_caching or request.skip_reading_prefix_cache:
            return False
        (blocks,), _ = manager.coordinator.find_longest_cache_hit(
            request.block_hashes, request.num_tokens - 1
        )
        if not blocks or request.num_tokens - len(blocks) * self.block_size > 2 * self.block_size:
            return False
        pages = (request.num_tokens + self.block_size - 1) // self.block_size
        reused = sum(block.ref_cnt > 0 for block in blocks)
        return pages - reused <= free

    def _select_waiting_queue_for_scheduling(self):
        queue = super()._select_waiting_queue_for_scheduling()
        if queue is not self.waiting or not queue:
            return queue
        head = queue.peek_request()
        backfills = self._backfills_by_head.get(head.request_id, 0)
        if head.status != RequestStatus.WAITING or backfills >= 4:
            return queue
        free = self._free_pages()
        if self._prompt_pages(head) <= free:
            return queue
        for request in islice(queue, 1, 9):
            if request.status == RequestStatus.WAITING and self._prompt_pages(request) <= free:
                # Keep the blocked request's budget when the promoted request is scheduled.
                queue.remove_request(request)
                queue.prepend_request(request)
                self._backfills_by_head[head.request_id] = backfills + 1
                self._batch_stats["backfills"] += 1
                break
        return queue

    def _schedule_after_early_completion(self):
        decoding = {
            request.request_id for request in self.running
            if request.num_computed_tokens - request.num_output_placeholders >= request.num_prompt_tokens
        }
        capacity = self.max_num_running_reqs
        hold_for_group = False
        if self.waiting and not self.finished_recving_kv_req_ids:
            head = self.waiting.peek_request()
            free = self._free_pages()
            fits_pair = False
            if capacity - len(self.running) >= 2 and head.status == RequestStatus.WAITING:
                after_head = free - self._prompt_pages(head)
                fits_pair = any(
                    request.status == RequestStatus.WAITING and self._prompt_pages(request) <= after_head
                    for request in islice(self.waiting, 1, 9)
                )
            hold_for_group = not fits_pair and head.status == RequestStatus.WAITING
            if hold_for_group and 0 < len(self.running) < capacity and self._ready_short_suffix(head, free):
                self._batch_stats["ready_suffix_bypasses"] += 1
                hold_for_group = False

        if hold_for_group:
            now = monotonic_ns()
            if self._prefill_deadline is None:
                self._prefill_deadline = now + self._max_hold_ns
            if now < self._prefill_deadline:
                self._batch_stats["held_steps"] += 1
                self.max_num_running_reqs = len(self.running)
        else:
            self._prefill_deadline = None
        try:
            output = super()._schedule_after_early_completion()
        finally:
            self.max_num_running_reqs = capacity

        for request in output.scheduled_new_reqs:
            self._backfills_by_head.pop(request.req_id, None)
        if self._backfills_by_head:
            self._backfills_by_head = {
                key: count for key, count in self._backfills_by_head.items() if key in self.requests
            }
        if output.total_num_scheduled_tokens:
            decode = sum(count for request, count in output.num_scheduled_tokens.items() if request in decoding)
            prefill = output.total_num_scheduled_tokens - decode
            if prefill:
                self._prefill_deadline = None
            kind = "mixed_steps" if decode and prefill else "decode_only_steps" if decode else "prefill_only_steps"
            self._batch_stats[kind] += 1
            self._batch_stats["decode_tokens"] += decode
            self._batch_stats["prefill_tokens"] += prefill
        return output

    def shutdown(self):
        write_json(self._batch_stats, self._stats_path)
        super().shutdown()
