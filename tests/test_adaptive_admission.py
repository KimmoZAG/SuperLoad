import os
import tempfile
import unittest
from types import SimpleNamespace

from test_cost_connector import connector_class
from superload.integrations.dynamic import DynamicConfig, DynamicIndex


def request(number, reused=False):
    return SimpleNamespace(
        request_id=str(number),
        prompt_token_ids=[number] * 4120,
        cache_salt=None,
        mm_features=None,
        lora_request=None,
        prompt_embeds=None,
        num_preemptions=0,
        _superload_reused=reused,
    )


class AdaptiveTest(unittest.TestCase):
    def config(self, **opts):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return DynamicConfig(
            dict(
                path=folder.name, admission="adaptive", dynamic_store_mib=142, write_min_tokens=4096
            )
            | opts,
            "test",
        )

    def test_threshold_and_reuse(self):
        cfg = self.config()
        self.assertTrue(cfg.may_write(request(1), SimpleNamespace(pages=70)))
        self.assertFalse(cfg.may_write(request(1), SimpleNamespace(pages=71)))
        self.assertTrue(cfg.may_write(request(1, True), SimpleNamespace(pages=71)))
        self.assertFalse(
            self.config(admission_threshold_pct=20).may_write(request(1), SimpleNamespace(pages=29))
        )
        with self.assertRaises(ValueError):
            cfg.may_write(request(1))

    def test_gates_still_apply(self):
        cfg = self.config()
        for attr, value in [
            ("cache_salt", "private"),
            ("prompt_token_ids", [1] * 4095),
            ("resumable", True),
            ("num_preemptions", 1),
        ]:
            req = request(1, True)
            setattr(req, attr, value)
            self.assertFalse(cfg.may_write(req, SimpleNamespace(pages=0)))

    def test_options(self):
        for value in [False, 0, 1.5, 100, None]:
            with self.assertRaises(ValueError):
                self.config(admission_threshold_pct=value)
        with self.assertRaises(ValueError):
            self.config(write_back=False, write_min_tokens=0)
        with self.assertRaises(ValueError):
            self.config(admission="always", admission_threshold_pct=25)

    @unittest.skipUnless(os.name == "posix", "Linux store locks")
    def test_same_step_threshold_and_reopen(self):
        cfg = self.config()
        index = DynamicIndex(cfg)
        self.addCleanup(index.close)
        cls = connector_class()
        host = object.__new__(cls)
        host.dynamic, host.index = cfg, index
        host.budget = host.pending_prefixes = None
        host.write_candidates, host.pending, host.mode = {}, [], "dynamic"
        host._snapshot = lambda request_id, *args: request_id
        batch = []
        # The first reservation reaches 50%. The second must now wait for
        # reuse, but the third was observed on a previous request.
        for r in [request(1), request(2), request(3, True)]:
            host.update_state_after_alloc(r, None, 0)
            batch.append(SimpleNamespace(req_id=r.request_id, num_computed_tokens=0, block_ids=[]))
        metadata = host.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=batch, num_scheduled_tokens={r.req_id: 4096 for r in batch}
            )
        )
        self.assertEqual(metadata.saves, ["1", "3"])
        self.assertFalse(host.write_candidates)
        index.publish((0, 1), tuple(index.pending.values()))
        index.close()
        restored = DynamicIndex(cfg)
        self.addCleanup(restored.close)
        self.assertEqual(restored.pages, 142)
        self.assertFalse(cfg.may_write(request(4), restored))
        self.assertFalse(restored.history.observe(request(4).prompt_token_ids))
        self.assertTrue(restored.history.observe(request(4).prompt_token_ids))
