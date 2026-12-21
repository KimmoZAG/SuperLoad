"""Exercise vLLM's probe, allocation and TP completion sequence without an NPU."""

import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from superload.integrations import hybrid
from superload.integrations.reload_cost import ReloadBudget, ReloadCosts


def connector_class():
    interfaces = SimpleNamespace(
        KVConnectorBase_V1=type("Base", (), {}), KVConnectorMetadata=object,
        KVConnectorRole=object, KVConnectorWorkerMetadata=object,
        SupportsHMA=type("HMA", (), {}))
    modules = {
        "torch": SimpleNamespace(), "torch_npu": SimpleNamespace(),
        "vllm.distributed.kv_transfer.kv_connector.v1.base": interfaces,
        "vllm.distributed.parallel_state": SimpleNamespace(get_tensor_model_parallel_rank=lambda: 0),
        "vllm.v1.kv_cache_interface": SimpleNamespace(FullAttentionSpec=object, MambaSpec=object),
    }
    spec = importlib.util.spec_from_file_location(
        "superload.integrations._test_cost", Path(hybrid.__file__).with_name("hybrid_vllm.py"))
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules | {spec.name: module}):
        spec.loader.exec_module(module)
    return module.SuperLoadHybridConnector


class ConnectorCostTest(unittest.TestCase):
    def test_span_upload_respects_resident_prefix_and_private_scratch(self):
        page = hybrid.PAGE
        for enabled, cached in ((False, 0), (True, 0), (True, 2048)):
            with self.subTest(enabled=enabled, cached=cached):
                c = self.conn
                c.span_upload = enabled
                c.active, c.scheduler, c.window, c.device = {}, Mock(), Mock(), "npu"
                tensor = SimpleNamespace(data_ptr=lambda: 100 * page)
                torch = c.start_load_kv.__globals__["torch"]
                torch.empty = Mock(return_value=tensor)
                torch.uint8 = "uint8"
                transfer = SimpleNamespace(request_id="first", cached_tokens=cached)
                c._get_connector_metadata = lambda: SimpleNamespace(transfers=[transfer])
                c._extent = lambda _: SimpleNamespace(first_page=7, blocks=3)
                c._spans = lambda _: [(None if cached else page, page + 1), (5 * page, 2 * page - 9)]
                c.start_load_kv(None)
                self.assertIs(c.active["first"][1], tensor)
                if enabled and not cached:
                    c.scheduler.submit_scattered.assert_not_called()
                    offsets, destinations = c.scheduler.submit_spans.call_args.args
                    self.assertEqual(list(offsets), [7, 8, 9])
                    self.assertEqual(destinations, [(page, page+1), (5*page, 2*page-9), (100*page, 8)])
                else:
                    c.scheduler.submit_spans.assert_not_called()
                    offsets, destinations = c.scheduler.submit_scattered.call_args.args
                    self.assertEqual(list(offsets), [8, 9] if cached else [7, 8, 9])
                    if cached:
                        self.assertEqual(destinations[0][0], (100*page, 1))
                        self.assertEqual(destinations[1][-1], (100*page+1, 8))
                    self.assertTrue(all(addr is not None for spans in destinations for addr, _ in spans))

    def setUp(self):
        self.conn = c = object.__new__(connector_class())
        c.mode = "load"
        c.prefill_policy = "shared"
        c.dynamic = None
        c.budget = ReloadBudget(ReloadCosts(55, 400, 20, 15))
        c.decisions = io.StringIO()
        c.pending = []
        c.pending_prefixes = None
        c.lookup_prefix_blocks = None
        c.prefix_reuse = False
        c.index = SimpleNamespace(match=lambda tokens: ("key", 4096))
        c.block_size = 2048
        c.states = (False, True)
        c._kv_cache_config = SimpleNamespace(num_blocks=9)
        self.blocks = SimpleNamespace(get_block_ids=lambda: ([1, 2], [0, 3]))
        self.req = SimpleNamespace(request_id="first", cache_salt=None, prompt_token_ids=[1]*4097,
                                   prompt_embeds=None, mm_features=[], lora_request=None, num_preemptions=0,
                                   skip_reading_prefix_cache=False)

    def test_queue_rejection_and_completion(self):
        c, req = self.conn, self.req
        self.assertEqual(c.get_num_new_matched_tokens(req, 0), (4096, True))
        self.assertEqual(c.get_num_new_matched_tokens(req, 0), (4096, True))
        self.assertEqual(c.budget.pages, 0)
        c.update_state_after_alloc(req, self.blocks, 4096)
        self.assertEqual(c.budget.pages, 71)
        second = SimpleNamespace(**(vars(req) | dict(request_id="second")))
        self.assertEqual(c.get_num_new_matched_tokens(second, 0), (0, False))
        c.update_state_after_alloc(second, self.blocks, 0)
        self.assertEqual(len(c.pending), 1)
        self.assertEqual(c.budget.pages, 71)
        c.update_connector_output(SimpleNamespace(finished_recving={"first"}))
        self.assertEqual(c.get_num_new_matched_tokens(second, 0), (4096, True))
        logs = [json.loads(row) for row in c.decisions.getvalue().splitlines()]
        self.assertEqual([r["allocated_tokens"] for r in logs], [4096, 0])
        self.assertEqual([r["pending_pages"] for r in logs], [0, 71])

    def test_source_tracks_allocation_not_candidate(self):
        c, req = self.conn, self.req
        c.prefill_policy = "by_source"
        req.num_preemptions = 0
        other = SimpleNamespace(**dict(vars(req), request_id="other"))
        self.assertEqual(c.get_num_new_matched_tokens(req, 0), (4096, True))
        self.assertFalse(hasattr(req, "_superload_restore_epoch"))
        c.update_state_after_alloc(req, self.blocks, 4096)
        self.assertEqual(req._superload_restore_epoch, 0)
        self.assertEqual(c.get_num_new_matched_tokens(other, 0), (0, False))
        c.update_state_after_alloc(other, self.blocks, 0)
        self.assertFalse(hasattr(other, "_superload_restore_epoch"))

    def test_bypass_paths_clear_stale_estimate(self):
        c, req = self.conn, self.req
        c.get_num_new_matched_tokens(req, 0)
        req.cache_salt = "private"
        self.assertEqual(c.get_num_new_matched_tokens(req, 0), (0, False))
        c.update_state_after_alloc(req, self.blocks, 0)
        req.cache_salt = None
        self.assertEqual(c.get_num_new_matched_tokens(req, 2048), (0, False))
        c.update_state_after_alloc(req, self.blocks, 0)
        self.assertFalse(c.decisions.getvalue())
        self.assertEqual(c.budget.pages, 0)

    def test_partial_allocation_never_charges_the_queue(self):
        self.conn.get_num_new_matched_tokens(self.req, 0)
        with self.assertRaises(RuntimeError):
            self.conn.update_state_after_alloc(self.req, self.blocks, 2048)
        self.assertEqual(self.conn.budget.pages, 0)

    def test_default_still_reloads_short_hits(self):
        self.conn.budget = None
        self.conn.index.match = lambda tokens: ("key", 128)
        self.assertEqual(self.conn.get_num_new_matched_tokens(self.req, 0), (128, True))

    def test_cached_hybrid_block_only_reserves_the_external_suffix(self):
        c, req = self.conn, self.req
        c.prefix_reuse = True
        c.pending_prefixes = Mock()
        c.pending_prefixes.should_wait.return_value = False
        c.lookup_prefix_blocks = Mock()
        c._matching_attention = Mock(return_value=True)
        c.budget = ReloadBudget(ReloadCosts(200, 400, 0, 0))
        self.assertEqual(c.get_num_new_matched_tokens(req, 128), (0, False))
        self.assertEqual(c.get_num_new_matched_tokens(req, 2048), (2048, True))
        c.update_state_after_alloc(req, self.blocks, 2048)
        transfer, = c.pending
        self.assertEqual(transfer.cached_tokens, 2048)
        self.assertEqual(c.budget.pages, 51)
        c.planes = [(0, SimpleNamespace(data_ptr=lambda: 100), hybrid.PAGE),
                    (1, SimpleNamespace(data_ptr=lambda: 1000), 64)]
        self.assertEqual(list(c._spans(transfer)), [(None, hybrid.PAGE), (100 + 2 * hybrid.PAGE, hybrid.PAGE), (1192, 64)])

    def test_resident_prefix_does_not_mix_unverified_snapshots(self):
        c, req = self.conn, self.req
        c.prefix_reuse = True
        c.pending_prefixes = Mock()
        c.lookup_prefix_blocks = Mock()
        c._matching_attention = Mock(return_value=False)
        self.assertEqual(c.get_num_new_matched_tokens(req, 2048), (0, False))
        self.assertIsNone(req._superload_match)
