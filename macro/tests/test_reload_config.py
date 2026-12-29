import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock, patch

from macro import sharegpt_serving
from superload.integrations.prefix_store import PrefixStore
from superload.runtime import ReadChunkPolicy


POLICY = {"candidates": [2, 4], "upper_ns": [10, 20, 30, 40], "history_ns": 100,
          "blocking_budget_ns": 20, "epsilon": 0.1, "delta": 0.01}


class EngineConfigured(Exception):
    pass


class SharedReloadConfigTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = self.root / "serving-plan.json"
        self.plan.write_text(json.dumps({"model": "model", "max_context": 1024}))
        store = PrefixStore(self.root / "prefix-store", model="model:None:bf16:auto",
                            block_size=128, create=True)
        store.page_bytes = 2
        store.append("seed", 4, [b"kv"] * 4)

    def capture_transfer(self, *flags):
        stub = Mock(side_effect=EngineConfigured)
        modules = {
            "vllm": ModuleType("vllm"),
            "vllm.config": NS(KVTransferConfig=NS),
            "vllm.config.compilation": NS(CompilationMode=NS()),
            "vllm.engine.arg_utils": NS(AsyncEngineArgs=NS),
            "vllm.sampling_params": NS(RequestOutputKind=NS(), SamplingParams=NS),
            "vllm.v1.engine.async_llm": NS(AsyncLLM=NS(from_engine_args=stub)),
        }
        with patch.dict(sys.modules, modules), patch.object(sys, "argv", [
            "sharegpt_serving", "superload", "--work", str(self.root), *flags,
        ]):
            with self.assertRaises(EngineConfigured):
                sharegpt_serving.main()
        return stub.call_args.args[0].kv_transfer_config

    def test_whole_page_read_sharing_does_not_charge_new_byte_staging(self):
        page_bytes = 4096
        row = {"request_id": "joint-reload", "hbm_prefix_bytes": 0}
        event = {"blocks": 3, "bytes": 3 * page_bytes, "ready_ms": 1.0, "storage_bytes": 0,
                 "cached_pages": 3, "recovered_pages": 0, "host_cache_ns": 0, "read_calls": 0,
                 "disk_ns": 0, "upload_ns": 10, "shared_read_pages": 3,
                 "staging_payload_bytes": 0, "staging_peak_bytes": 0}
        sharegpt_serving._attach_reload_attempt(row, event, 3, page_bytes, False, True)
        self.assertEqual(row["transferred_bytes"], 3 * page_bytes)
        self.assertEqual(row["staging_payload_bytes"], 0)
        with self.assertRaisesRegex(RuntimeError, "incorrect staging charge"):
            sharegpt_serving._attach_reload_attempt(
                row, event | {"staging_payload_bytes": page_bytes}, 3, page_bytes, False, True,
            )

    def test_same_json_reaches_macro_and_vllm_worker(self):
        options = {"io": "buffered", "cached_pages": [], "buffer_count": 2, "priority_burst": 3,
                   "coalesce_scattered": True, "short_pages": 2, "share_reads": True, "read_chunk_policy": POLICY}
        path = self.root / "connector.json"
        path.write_text(json.dumps({"kv_connector_extra_config": options}))
        transfer = self.capture_transfer("--kv-connector-extra-config", str(path))
        self.assertEqual(transfer.kv_connector, "SuperLoadConnector")
        settings = transfer.kv_connector_extra_config
        self.assertNotIn("min_chunk_pages", settings)
        self.assertEqual(settings["chunk_pages"], 4)
        for key in options.keys() - {"read_chunk_policy"}:
            self.assertEqual(settings[key], options[key])

        class BaseConnector:
            def __init__(self, config, role, cache_config):
                self._kv_transfer_config = config.kv_transfer_config

        base = NS(KVConnectorBase_V1=BaseConnector, KVConnectorMetadata=object,
                  KVConnectorRole=NS(SCHEDULER="scheduler"))
        spec = importlib.util.spec_from_file_location(
            "superload.integrations._reload_connector_test",
            Path(__file__).resolve().parents[2] / "superload/integrations/vllm_ascend.py",
        )
        module = importlib.util.module_from_spec(spec)
        modules = {spec.name: module, "torch": ModuleType("torch"), "torch_npu": ModuleType("torch_npu"),
                   "vllm.distributed.kv_transfer.kv_connector.v1.base": base}
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(module)
        config = NS(kv_transfer_config=transfer, parallel_config=NS(world_size=1), speculative_config=None,
                    cache_config=NS(block_size=128, cache_dtype="auto"),
                    model_config=NS(model="model", revision=None, dtype="bf16"))
        worker = module.SuperLoadConnector(config, "worker", NS(kv_cache_groups=[None]))
        self.addCleanup(worker.shutdown)
        worker._planes = [(NS(device=NS(index=0)), 2)]
        with patch.object(worker, "_inspect_kv_cache_layout", return_value=[]), \
                patch.object(module, "Ascend"), patch.object(module, "ReloadScheduler") as scheduler:
            worker.register_kv_caches({})
        kwargs = scheduler.call_args.kwargs
        self.assertEqual(kwargs["priority_burst"], 3)
        self.assertTrue(kwargs["coalesce_scattered"])
        self.assertTrue(kwargs["share_reads"])
        self.assertEqual(kwargs["read_chunk_policy"], ReadChunkPolicy.from_config(POLICY))
        self.assertEqual(kwargs["read_chunk_policy"].select(4, True, 0), (2, "contention"))

    def test_native_nz_keeps_explicit_values_over_derived_defaults(self):
        (self.root / "prefix-store" / "native-page-aliases.json").write_text("{}")
        path = self.root / "connector.json"
        options = {"byte_staging": True, "buffer_count": 2, "buffer_pages": 56,
                   "host_cache_pages": 5, "cached_pages": [], "nz_canonical_pages": False,
                   "share_reads": False, "contended_chunk_pages": 2}
        path.write_text(json.dumps(options))
        transfer = self.capture_transfer("--kv-connector-extra-config", str(path),
                                         "--mla-nz", "--superload-cache", "raw", "--share-kv-reads")
        self.assertEqual(transfer.kv_connector, "NZSuperLoadConnector")
        self.assertNotIn("min_chunk_pages", transfer.kv_connector_extra_config)
        for key in options.keys() - {"nz_canonical_pages"}:
            self.assertEqual(transfer.kv_connector_extra_config[key], options[key])
        self.assertFalse(transfer.kv_connector_extra_config.get("nz_canonical_pages", False))

    def test_frozen_profile_and_conflicting_cli_rules(self):
        path = self.root / "summary.json"
        path.write_text(json.dumps({"frozen_config": POLICY}))
        flags = ["--read-chunk-policy", str(path), "--mla-nz", "--superload-cache", "raw", "--share-kv-reads"]
        transfer = self.capture_transfer(*flags)
        self.assertEqual(transfer.kv_connector_extra_config["chunk_pages"], 4)
        self.assertTrue(transfer.kv_connector_extra_config["share_reads"])
        self.assertNotIn("read_workers", transfer.kv_connector_extra_config["read_chunk_policy"])
        with patch.object(sys, "argv", ["sharegpt_serving", "superload", "--work", str(self.root),
                                       *flags, "--min-chunk-pages", "2"]), redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as failed:
                sharegpt_serving.main()
        self.assertEqual(failed.exception.code, 2)
        self.assertIn("no other high-load chunk rules", err.getvalue())

    def test_frozen_parallel_profile_requires_its_calibrated_worker_limit(self):
        path = self.root / "summary.json"
        path.write_text(json.dumps({"frozen_config": POLICY | {"read_workers": 256}}))
        flags = ["--read-chunk-policy", str(path), "--qwen3-gqa-nz", "--sync-scheduling"]
        settings = self.capture_transfer(*flags).kv_connector_extra_config
        self.assertEqual(settings["read_workers"], 256)
        self.assertEqual(settings["read_chunk_policy"]["read_workers"], 256)
        with patch.object(sys, "argv", ["sharegpt_serving", "superload", "--work", str(self.root),
                                       *flags, "--read-workers", "1"]), redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as failed:
                sharegpt_serving.main()
        self.assertEqual(failed.exception.code, 2)
        self.assertIn("requires the calibrated SuperLoad read worker limit", err.getvalue())
