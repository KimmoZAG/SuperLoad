import unittest
from types import SimpleNamespace
from unittest.mock import patch

from superload.integrations.dynamic import DynamicConfig, Entry, RecentPrefixes


class TestHybridSplit(unittest.TestCase):
    def setUp(self):
        import importlib
        import sys

        class Scheduler:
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
