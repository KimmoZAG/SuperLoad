import importlib.util
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from macro.libra import scheduler_args
from superload.schemes.libra import BatchBudget, PROFILE_WINDOW


class BatchBudgetTest(unittest.TestCase):
    def test_uses_feedback_for_the_same_decode_batch_shape(self):
        policy = BatchBudget(target_ms=50)
        self.assertEqual(policy.prefill_tokens((), 1024), 1024)
        self.assertEqual(policy.prefill_tokens((128, 160), 1022), 128)
        policy.observe((128, 160), 128, 20)
        self.assertEqual(policy.prefill_tokens((129, 161), 1022), 256)
        policy.observe((129, 161), 256, 70)
        self.assertEqual(policy.prefill_tokens((130, 162), 1022), 192)
        self.assertEqual(policy.prefill_tokens((130, 162), 48), 48)
        self.assertEqual(policy.prefill_tokens((768, 1024), 1022), 128)

    def test_preserves_decode_when_decode_alone_exceeds_the_target(self):
        policy = BatchBudget(target_ms=50)
        policy.observe((256,), 0, 54)
        self.assertEqual(policy.prefill_tokens((255,), 1023), 0)
        policy.observe((256,), 0, 10)
        self.assertEqual(policy.prefill_tokens((255,), 1023), 128)

    def test_reprobes_prefill_after_an_old_slow_sample_expires(self):
        policy = BatchBudget(target_ms=50)
        policy.observe((256,), 1, 70)
        self.assertEqual(policy.prefill_tokens((256,), 1023), 0)
        for _ in range(PROFILE_WINDOW):
            policy.observe((256,), 0, 15)
        self.assertEqual(policy.prefill_tokens((256,), 1023), 128)


class SchedulerTest(unittest.TestCase):
    def test_vllm_adapter_reserves_decode_before_allocating_prefill_tokens(self):
        class Scheduler:
            def __init__(self, options):
                self.vllm_config = SimpleNamespace(additional_config=options)
                self.max_num_scheduled_tokens = 1024
                self.waiting = [SimpleNamespace(), SimpleNamespace()]
                self.skipped_waiting = [SimpleNamespace()]
                self.running = [
                    SimpleNamespace(request_id="prompt", num_tokens=512, num_computed_tokens=0, num_output_tokens=0),
                    SimpleNamespace(request_id="decode", num_tokens=256, num_computed_tokens=255, num_output_tokens=3),
                ]

            def schedule(self):
                scheduled = {}
                remaining = self.max_num_scheduled_tokens
                for request in self.running:
                    if not remaining:
                        break
                    amount = min(remaining, request.num_tokens - request.num_computed_tokens)
                    scheduled[request.request_id] = amount
                    remaining -= amount
                return SimpleNamespace(num_scheduled_tokens=scheduled, total_num_scheduled_tokens=sum(scheduled.values()))

            def update_from_output(self, scheduler_output, model_runner_output):
                return model_runner_output

        name = "superload.integrations.libra_vllm"
        path = Path(__file__).parents[2] / "superload/integrations/libra_vllm.py"
        spec = importlib.util.spec_from_file_location(name, path)
        adapter = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"vllm.v1.core.sched.scheduler": SimpleNamespace(Scheduler=Scheduler)}):
            spec.loader.exec_module(adapter)
        with TemporaryDirectory() as directory:
            stats = Path(directory) / "batches.jsonl"
            engine_options = scheduler_args(50, stats)
            self.assertEqual(engine_options["scheduler_cls"], f"{name}.LibraScheduler")
            scheduler = adapter.LibraScheduler(engine_options["additional_config"])
            with patch.object(adapter, "perf_counter_ns", side_effect=(0, 70_000_000, 80_000_000)):
                first = scheduler.schedule()
                self.assertEqual(list(first.num_scheduled_tokens.items()), [("decode", 1), ("prompt", 128)])
                self.assertEqual(scheduler.max_num_scheduled_tokens, 1024)
                self.assertEqual(scheduler.update_from_output(first, "model output"), "model output")
                self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"decode": 1, "prompt": 64})
            self.assertEqual(json.loads(stats.read_text(encoding="utf-8")), {
                "decode_requests": 1, "decode_context_tokens": 256, "prefill_tokens": 128,
                "prefill_budget_tokens": 128, "step_ms": 70.0, "waiting_requests": 3, "active_prefills": 1,
            })
