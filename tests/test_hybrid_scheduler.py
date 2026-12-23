import unittest
from types import SimpleNamespace
from unittest.mock import patch

from superload.integrations.dynamic import DynamicConfig, Entry, RecentPrefixes


class TestHybridSplit(unittest.TestCase):
    def setUp(self):
        import importlib
        import sys

        class Scheduler:
            def __init__(self):
                self.connector = None

            def schedule(self):
                return self.run_step()

            def add_request(self, request):
                self.requests[request.request_id] = request

            def _mamba_block_aligned_split(self, request, budget, local, external):
                return budget

        name = "superload.integrations.hybrid_scheduler"
        with patch.dict(sys.modules, {"vllm.v1.core.sched.scheduler": SimpleNamespace(Scheduler=Scheduler)}):
            sys.modules.pop(name, None)
            self.scheduler = importlib.import_module(name).SuperLoadHybridScheduler()
        self.request = SimpleNamespace(prompt_token_ids=list(range(681)), num_prompt_tokens=681,
                                       cache_salt=None, mm_features=[], lora_request=None,
                                       prompt_embeds=None, num_preemptions=0, num_computed_tokens=0,
                                       request_id="a", resumable=False)
        self.index = SimpleNamespace(candidate=lambda tokens: Entry("k", 640, 0))
        self.scheduler.requests = {}
        self.config = DynamicConfig(dict(path=".", dynamic_store_mib=64, snapshot_stride=128), "id")
        self.scheduler.connector = SimpleNamespace(mode="dynamic", index=self.index, dynamic=self.config)

    def split(self, budget, local=0, external=0):
        return self.scheduler._mamba_block_aligned_split(self.request, budget, local, external)

    def test_only_short_eligible_prefill_splits_at_a_new_boundary(self):
        self.assertEqual(self.split(681), 640)
        self.assertEqual(self.split(681, local=1), 681)
        self.assertEqual(self.split(681, external=1), 681)
        self.assertEqual(self.split(384), 384)
        self.request.num_computed_tokens = 128
        self.assertEqual(self.split(553), 512)
        self.request.num_computed_tokens = 640
        self.assertEqual(self.split(41), 41)
        self.assertEqual(self.split(42), 42)

    def test_no_admission_preserves_the_base_scheduler(self):
        self.scheduler.connector.mode = "load"
        self.assertEqual(self.split(681), 681)
        self.scheduler.connector.mode = "dynamic"
        self.request.cache_salt = "private"
        self.assertEqual(self.split(681), 681)
        self.request.cache_salt = None
        self.request.num_prompt_tokens = 2048
        self.assertEqual(self.split(2048), 2048)
        self.request.num_prompt_tokens = 681
        self.index.candidate = lambda tokens: None
        self.assertEqual(self.split(681), 681)

    def test_state_is_local_to_one_scheduler_call(self):
        sched = self.scheduler
        sched.connector.prefill_policy = "by_state"
        sched.need_mamba_block_aligned_split = True
        sched.run_step = lambda: (self.split(681), self.split(553, local=128))
        self.assertEqual(sched.schedule(), (640, 0))
        sched.run_step = lambda: (self.split(553, external=128), self.split(681))
        self.assertEqual(sched.schedule(), (553, 0))
        self.request.num_computed_tokens = 128
        sched.run_step = lambda: (self.split(553, local=128), self.split(553))
        self.assertEqual(sched.schedule(), (553, 512))
        self.assertIsNone(sched._prefill_gate)

    def test_source_tracks_completed_async_allocations_until_preemption(self):
        sched = self.scheduler
        sched.connector.prefill_policy = "by_source"
        sched.need_mamba_block_aligned_split = True
        req = self.request
        req.cache_salt = "disable-writes"

        def step():
            req.num_computed_tokens = 0
            local = self.split(553, local=128)
            req.num_computed_tokens = 128
            resumed = self.split(553)
            req.num_computed_tokens = 0
            external = self.split(553, external=128)
            fresh = self.split(681)
            return local, resumed, external, fresh

        sched.run_step = step
        req._superload_estimate = object()
        self.assertEqual(sched.schedule(), (553, 553, 0, 681))
        req._superload_restore_epoch = 0
        self.assertEqual(sched.schedule(), (553, 0, 0, 681))
        req.num_preemptions += 1
        self.assertEqual(sched.schedule(), (553, 553, 0, 681))

    def test_failed_step_does_not_leak_a_reservation(self):
        sched = self.scheduler
        sched.connector.prefill_policy = "single"
        sched.need_mamba_block_aligned_split = False
        with self.assertRaises(RuntimeError):
            sched.schedule()
        sched.need_mamba_block_aligned_split = True

        def fail():
            self.assertEqual(self.split(681), 640)
            raise ValueError("aborted step")

        sched.run_step = fail
        with self.assertRaises(ValueError):
            sched.schedule()
        self.assertIsNone(sched._prefill_gate)
        sched.run_step = lambda: (self.split(681), self.split(681))
        self.assertEqual(sched.schedule(), (640, 0))
        sched.connector.prefill_policy = "shared"
        self.assertEqual(sched.schedule(), (640, 640))

    def test_second_touch_counts_requests_once_and_excludes_private_prompts(self):
        self.config.admission = "second_touch"
        self.index.history = RecentPrefixes(128)
        private = SimpleNamespace(**(vars(self.request) | dict(cache_salt="private", request_id="p")))
        self.scheduler.add_request(private)
        self.assertFalse(self.index.history.keys)
        self.scheduler.add_request(self.request)
        self.assertEqual(self.split(681), 681)
        self.assertEqual(self.split(681), 681)
        self.assertFalse(self.config.may_write(self.request))
        self.request = SimpleNamespace(**(vars(self.request) | dict(request_id="b")))
        self.scheduler.add_request(self.request)
        self.assertEqual(self.split(681), 640)
        self.assertTrue(self.config.may_write(self.request))

    def test_profile_decision_is_stable_across_probes(self):
        self.config = DynamicConfig(dict(
            path=".", dynamic_store_mib=128, snapshot_stride=128,
            write_profile={"640": dict(gain_ms=40, write_ms=80, max_hits=3)}), "id")
        self.scheduler.connector.dynamic = self.config
        self.index.history = RecentPrefixes(128)
        for i in range(4):
            self.request = SimpleNamespace(**(vars(self.request) | dict(request_id=str(i))))
            self.scheduler.add_request(self.request)
            self.scheduler.add_request(self.request)
            self.assertEqual(self.request._superload_previous, i)
            self.assertEqual(self.split(681), 640 if i == 3 else 681)
            self.assertEqual(self.split(681), 640 if i == 3 else 681)

    def test_hotspot_counts_arrivals_once_and_forgets_idle_streaks(self):
        self.config = DynamicConfig(dict(
            path=".", dynamic_store_mib=128, snapshot_stride=128,
            write_hotspot=dict(max_gap=2, min_visits=4, multiplier=4),
            write_profile={"640": dict(gain_ms=66, write_ms=892, max_hits=16)}), "id")
        self.scheduler.connector.dynamic = self.config
        self.index.history = RecentPrefixes(128, hotspot=self.config.hotspot)
        for i in range(6):
            if i == 5:
                self.index.history.observe_count([42])
                self.index.history.observe_count([43])
            self.request = SimpleNamespace(**(vars(self.request) | dict(request_id=str(i))))
            for _ in range(2):
                self.scheduler.add_request(self.request)
                self.assertEqual(self.request._superload_previous, i)
                self.assertEqual(self.split(681), 640 if i == 4 else 681)

    def test_history_is_bounded_and_observes_shorter_prefixes(self):
        tokens = list(range(4096))
        history = RecentPrefixes(128, limit=3)
        self.assertFalse(history.observe(tokens))
        self.assertEqual(len(history.keys), 3)
        self.assertTrue(history.observe(tokens[:2050]))
        self.assertFalse(history.observe(tokens[:130]))
        self.assertFalse(history.observe(tokens[:10]))
        self.assertTrue(history.observe(tokens[:135]))
        with self.assertRaises(ValueError):
            DynamicConfig(dict(path=".", dynamic_store_mib=64, admission="unknown"), "id")
