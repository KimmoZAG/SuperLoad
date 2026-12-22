import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from superload.integrations.dynamic import DynamicConfig, DynamicIndex, RecentPrefixes


class TestWriteProfile(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.params = dict(gain_ms=40, write_ms=100, max_hits=4)
        self.options = dict(path=tmp.name, dynamic_store_mib=240, write_profile={"4096": self.params})
        self.req = SimpleNamespace(cache_salt=None, prompt_token_ids=list(range(4200)),
                                   lora_request=None, mm_features=[], prompt_embeds=None, num_preemptions=0)

    def test_cold_history_and_break_even(self):
        cfg = DynamicConfig(self.options, "test")
        with patch("superload.integrations.dynamic.exclusive", side_effect=lambda p: Path(p).open("a+b")):
            idx = DynamicIndex(cfg)
        self.addCleanup(idx.close)
        self.assertFalse(cfg.may_write(self.req, idx))
        for n in range(5):
            self.req._superload_previous = idx.history.observe_count(self.req.prompt_token_ids)
            self.assertEqual(cfg.may_write(self.req, idx), n >= 3)
        self.req.cache_salt = "private"
        self.assertFalse(cfg.may_write(self.req, idx))
        self.req.cache_salt = None
        self.req.resumable = True
        self.assertFalse(cfg.may_write(self.req, idx))

    def test_no_unknown_lengths_cap_or_free_write(self):
        self.req._superload_previous = 400
        for row in [dict(self.params, max_hits=2), dict(self.params, gain_ms=0)]:
            cfg = DynamicConfig(self.options | dict(write_profile={"4096": row}), "test")
            self.assertFalse(cfg.may_write(self.req))
        self.req.prompt_token_ids = list(range(7000))
        self.assertFalse(DynamicConfig(self.options, "test").may_write(self.req))

    def test_shorter_prefix_and_eviction(self):
        history = RecentPrefixes(2048, limit=3)
        history.observe_count(list(range(7000)))
        self.assertEqual(history.observe_count(list(range(4500))), 1)
        history.observe_count([5] * 7000)
        self.assertEqual(history.observe_count(list(range(4500))), 0)

    def test_validation(self):
        for invalid in [None, {}, {"1": {}}, {"01": self.params}, {1: self.params},
                        {"1": dict(self.params, max_hits=True)}, {"1": dict(self.params, max_hits=0)},
                        {"1": dict(self.params, write_ms=0)}, {"1": dict(self.params, gain_ms=float("nan"))},
                        {"1": dict(self.params, extra=True)}]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                DynamicConfig(self.options | dict(write_profile=invalid), "test")
        with self.assertRaises(ValueError):
            DynamicConfig(self.options | dict(write_back=False), "test")
