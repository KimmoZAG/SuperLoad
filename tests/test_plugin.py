import os
import unittest
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from superload import plugin


class PluginTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, clear=True).start()
        patch.object(plugin, "_registered_factory", None).start()
        patch.object(plugin, "_effective_pid", None).start()
        self.load = patch.object(plugin, "import_module").start()
        self.factory = SimpleNamespace(register_connector=Mock())
        self.load.return_value = SimpleNamespace(KVConnectorFactory=self.factory)

    def test_default_off_and_kill_switch_prevent_host_import(self):
        plugin.register()
        os.environ["VLLM_HUST_SUPERLOAD_ENABLE"] = "1"
        os.environ["VLLM_HUST_SUPERLOAD_KILL_SWITCH"] = "1"
        plugin.register()
        self.load.assert_not_called()

    def test_registers_lazy_connector_once(self):
        os.environ["VLLM_HUST_SUPERLOAD_ENABLE"] = "1"
        with redirect_stderr(StringIO()) as evidence:
            plugin.register()
            plugin.register()
        self.assertEqual(self.factory.register_connector.call_args_list, [
            call("SuperLoadConnector", "superload.integrations.vllm_ascend", "SuperLoadConnector"),
            call("SuperLoadHybridConnector", "superload.integrations.hybrid_vllm",
                 "SuperLoadHybridConnector"),
        ])
        self.assertEqual(evidence.getvalue().splitlines(), [
            f"EVIDENCE installed mechanism=superload pid={os.getpid()}"
        ])

    def test_incompatible_factory_fails(self):
        os.environ["VLLM_HUST_SUPERLOAD_ENABLE"] = "1"
        self.load.return_value = SimpleNamespace()
        with self.assertRaisesRegex(RuntimeError, "KVConnectorFactory.register_connector"):
            plugin.register()

    def test_runtime_evidence_is_separate_and_once_per_process(self):
        with redirect_stderr(StringIO()) as evidence, patch.object(plugin, "getpid") as pid:
            pid.side_effect = [100, 100, 200]
            plugin.note_runtime_effective()
            plugin.note_runtime_effective()
            plugin.note_runtime_effective()
        self.assertEqual(evidence.getvalue().splitlines(), [
            "EVIDENCE runtime_effective mechanism=superload pid=100",
            "EVIDENCE runtime_effective mechanism=superload pid=200",
        ])
