import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class SchedulerStub:
    def __init__(self, group_size):
        transfer = SimpleNamespace(kv_connector_extra_config={
            "prefill_coalesce_ms": 140, "prefill_coalesce_seqs": group_size,
        })
        self.vllm_config = SimpleNamespace(kv_transfer_config=transfer)
        self.max_num_running_reqs = 4
        self.running = [SimpleNamespace(num_computed_tokens=128, num_prompt_tokens=128, num_output_placeholders=0)
                        for _ in range(3)]
        self.waiting = [object(), object()]
        self.finished_recving_kv_req_ids = set()

    def schedule(self):
        capacity = self.max_num_running_reqs
        admitted = self.waiting[:capacity - len(self.running)]
        return SimpleNamespace(capacity=capacity, scheduled_new_reqs=admitted,
                               scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set()))


class EarlySchedulerStub(SchedulerStub):
    def schedule(self):
        step = super().schedule()
        step.early_completions_checked = True
        return step


def load_scheduler(group_size=2, *, early=False):
    path = Path(__file__).resolve().parents[2] / "superload/integrations/prefill_vllm.py"
    spec = importlib.util.spec_from_file_location("superload.integrations._test_prefill_vllm", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict("sys.modules", {
        "vllm.v1.core.sched.scheduler": SimpleNamespace(Scheduler=SchedulerStub),
        "vllm.v1.core.sched.async_scheduler": SimpleNamespace(AsyncScheduler=SchedulerStub),
        "superload.integrations.early_vllm": SimpleNamespace(EarlyCompletionScheduler=EarlySchedulerStub),
    }):
        spec.loader.exec_module(module)
    scheduler_class = module.EarlyPrefillCoalescingScheduler if early else module.PrefillCoalescingScheduler
    return module, scheduler_class(group_size)


class PrefillCoalescingTest(unittest.TestCase):
    def test_a_single_vacancy_has_a_deadline_that_does_not_restart(self):
        module, scheduler = load_scheduler()
        with patch.object(module, "monotonic_ns", side_effect=(0, 100_000_000, 140_000_000, 220_000_000)):
            self.assertEqual([scheduler.schedule().capacity for _ in range(4)], [3, 3, 4, 4])
        self.assertEqual(scheduler.max_num_running_reqs, 4)
        self.assertEqual(scheduler._held_decode_steps, 2)

    def test_release_on_second_vacancy_or_an_already_running_prefill(self):
        module, scheduler = load_scheduler()
        with patch.object(module, "monotonic_ns", return_value=0):
            self.assertEqual(scheduler.schedule().capacity, 3)
            request = scheduler.running.pop()
            self.assertEqual(scheduler.schedule().capacity, 4)
            request.num_computed_tokens = 64
            scheduler.running.append(request)
            self.assertEqual(scheduler.schedule().capacity, 4)
        self.assertIsNone(scheduler._prefill_deadline_ns)
        self.assertEqual(scheduler._paired_prefill_steps, 1)

    def test_collect_four_vacancies_when_four_requests_are_waiting(self):
        module, scheduler = load_scheduler(4)
        scheduler.max_num_running_reqs = 6
        scheduler.running += scheduler.running[:2]
        scheduler.waiting += [object(), object()]
        with patch.object(module, "monotonic_ns", side_effect=(0, 60_000_000, 120_000_000)):
            self.assertEqual(scheduler.schedule().capacity, 5)
            del scheduler.running[-2:]
            self.assertEqual(scheduler.schedule().capacity, 3)
            scheduler.running.pop()
            step = scheduler.schedule()
        self.assertEqual(step.capacity, 6)
        self.assertEqual(len(step.scheduled_new_reqs), 4)
        self.assertEqual(scheduler._paired_prefill_steps, 1)

    def test_async_prefill_in_flight_does_not_trigger_a_hold(self):
        module, scheduler = load_scheduler(early=True)
        request = scheduler.running[0]
        request.num_output_placeholders = 1
        with patch.object(module, "monotonic_ns", return_value=0):
            inflight = scheduler.schedule()
            request.num_output_placeholders = 0
            decoding = scheduler.schedule()
        self.assertEqual(inflight.capacity, 4)
        self.assertEqual(decoding.capacity, 3)
        self.assertTrue(inflight.early_completions_checked)
        self.assertTrue(decoding.early_completions_checked)
