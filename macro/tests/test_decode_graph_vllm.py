import importlib
import sys
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch


WAITING = object()
PREEMPTED = object()


class WaitingQueue(deque):
    def peek_request(self):
        return self[0]

    remove_request = deque.remove
    prepend_request = deque.appendleft


class EarlySchedulerStub:
    def _select_waiting_queue_for_scheduling(self):
        return self.waiting


def new_request(name, tokens, status=WAITING):
    return SimpleNamespace(request_id=name, num_tokens=tokens, num_prompt_tokens=tokens,
                           num_computed_tokens=0, num_output_placeholders=0, status=status,
                           skip_reading_prefix_cache=False, block_hashes=[])


class DecodeGraphSchedulerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stubs = {
            "vllm.v1.request": SimpleNamespace(
                RequestStatus=SimpleNamespace(WAITING=WAITING, PREEMPTED=PREEMPTED)),
            "superload.integrations.early_vllm": SimpleNamespace(EarlyCompletionScheduler=EarlySchedulerStub),
        }
        with patch.dict(sys.modules, stubs):
            cls.module = importlib.import_module("superload.integrations.decode_graph_vllm")

    def setUp(self):
        self.scheduler = object.__new__(self.module.DecodeGraphScheduler)
        self.scheduler.max_num_running_reqs = 8
        self.scheduler.requests = {}
        self.scheduler.block_size = 128
        self.scheduler.kv_cache_manager = SimpleNamespace(enable_caching=False)
        self.scheduler._free_pages = Mock(return_value=3)
        self.scheduler._max_hold_ns = 80
        self.scheduler._prefill_deadline = None
        self.scheduler._backfills_by_head = {}
        self.scheduler._batch_stats = dict(decode_only_steps=0, prefill_only_steps=0, mixed_steps=0,
                                           held_steps=0, decode_tokens=0, prefill_tokens=0, backfills=0,
                                           ready_suffix_bypasses=0)
        self.scheduler.finished_recving_kv_req_ids = set()
        self.scheduler.running = [new_request("decode1", 128), new_request("decode2", 128)]
        for request in self.scheduler.running:
            request.num_computed_tokens = 128

    def test_prefill_budget_counts_only_referenced_cache_hits_as_shared(self):
        lookup = Mock(return_value=(([SimpleNamespace(ref_cnt=1), SimpleNamespace(ref_cnt=0)],), 256))
        self.scheduler.kv_cache_manager = SimpleNamespace(
            enable_caching=True, coordinator=SimpleNamespace(find_longest_cache_hit=lookup)
        )
        request = new_request("partially-shared", 384)
        request.block_hashes = ["one", "two", "three"]
        self.assertEqual(self.scheduler._prompt_pages(request), 2)
        lookup.assert_called_once_with(request.block_hashes, 383)
        request.skip_reading_prefix_cache = True
        self.assertEqual(self.scheduler._prompt_pages(request), 3)
        self.assertEqual(lookup.call_count, 1)

    def test_backfill_budget_survives_other_queue_heads(self):
        blocked = new_request("blocked", 1024)
        tail = [new_request(f"small{index}", 128) for index in range(5)]
        self.scheduler.waiting = WaitingQueue([blocked, *tail])
        for candidate in tail[:4]:
            self.assertIs(self.scheduler._select_waiting_queue_for_scheduling().popleft(), candidate)
            self.scheduler.waiting.prepend_request(new_request("resume", 256, PREEMPTED))
            self.assertEqual(self.scheduler._select_waiting_queue_for_scheduling().popleft().request_id, "resume")
        self.assertIs(self.scheduler._select_waiting_queue_for_scheduling().peek_request(), blocked)

    def test_hold_expires_and_ready_kv_resumes_within_the_window(self):
        self.scheduler.waiting = WaitingQueue([new_request("one", 128)])
        called = []
        result = SimpleNamespace(total_num_scheduled_tokens=2, scheduled_new_reqs=[], num_scheduled_tokens={"decode1": 1, "decode2": 1})

        def base_schedule(scheduler):
            called.append(scheduler.max_num_running_reqs)
            return result

        with patch.object(EarlySchedulerStub, "_schedule_after_early_completion", base_schedule, create=True):
            with patch.object(self.module, "monotonic_ns", side_effect=[0, 79, 80]):
                self.scheduler._schedule_after_early_completion()
                self.scheduler._schedule_after_early_completion()
                self.scheduler._schedule_after_early_completion()
            with patch.object(self.module, "monotonic_ns", return_value=79):
                self.scheduler._prefill_deadline = 80
                self.scheduler.finished_recving_kv_req_ids.add("loaded")
                self.scheduler._schedule_after_early_completion()

        self.assertEqual(called, [2, 2, 8, 8])
        self.assertIsNone(self.scheduler._prefill_deadline)
        self.assertEqual(self.scheduler.max_num_running_reqs, 8)
        self.assertEqual(self.scheduler._batch_stats["decode_only_steps"], 4)

    def test_idle_queue_releases_a_group_before_the_deadline(self):
        self.scheduler.running = []
        self.scheduler.waiting = WaitingQueue([new_request("one", 128)])
        result = SimpleNamespace(total_num_scheduled_tokens=0, scheduled_new_reqs=[], num_scheduled_tokens={})
        with patch.object(EarlySchedulerStub, "_schedule_after_early_completion", return_value=result, create=True):
            with patch.object(self.module, "monotonic_ns", return_value=0):
                self.scheduler._schedule_after_early_completion()
                self.assertEqual(self.scheduler._batch_stats["held_steps"], 1)
            self.scheduler.waiting.append(new_request("two", 128))
            self.scheduler._schedule_after_early_completion()
        self.assertEqual(self.scheduler._batch_stats["held_steps"], 1)
        self.assertIsNone(self.scheduler._prefill_deadline)

    def test_ready_short_suffix_bypasses_holding_when_device_pages_fit(self):
        self.scheduler.waiting = WaitingQueue([new_request("short-suffix", 384)])
        self.scheduler.kv_cache_manager = SimpleNamespace(
            enable_caching=True, coordinator=SimpleNamespace(
                find_longest_cache_hit=Mock(return_value=(([SimpleNamespace(ref_cnt=1)],), 128))
            )
        )
        result = SimpleNamespace(total_num_scheduled_tokens=0, scheduled_new_reqs=[], num_scheduled_tokens={})
        capacities = []

        def base_schedule(scheduler):
            capacities.append(scheduler.max_num_running_reqs)
            return result

        with patch.object(EarlySchedulerStub, "_schedule_after_early_completion", base_schedule, create=True):
            self.scheduler._free_pages.return_value = 2
            self.scheduler._schedule_after_early_completion()
            self.scheduler._free_pages.return_value = 1
            self.scheduler._schedule_after_early_completion()

        self.assertEqual(capacities, [8, 2])
        self.assertEqual(self.scheduler._batch_stats["ready_suffix_bypasses"], 1)


if __name__ == "__main__":
    unittest.main()
