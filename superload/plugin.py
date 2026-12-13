"""Register SuperLoad through vLLM's native V1 KV connector factory."""

import os
import sys
from importlib import import_module
from os import getpid

CONNECTOR_NAME = "SuperLoadConnector"
CONNECTOR_MODULE = "superload.integrations.vllm_ascend"
FACTORY_MODULE = "vllm.distributed.kv_transfer.kv_connector.factory"

_registered_factory = None
_effective_pid = None


def _flag(name: str, default: str = "0") -> bool:
    return os.getenv(f"VLLM_HUST_SUPERLOAD_{name}", default).strip().lower() in {
        "1", "true", "yes", "on",
    }


def kill_switch_active() -> bool:
    return _flag("KILL_SWITCH")


def _evidence(event: str, pid: int) -> None:
    if _flag("EVIDENCE", default="1"):
        print(f"EVIDENCE {event} mechanism=superload pid={pid}", file=sys.stderr, flush=True)


def register() -> None:
    """Register a lazy connector in each vLLM process that loads the entry point."""
    global _registered_factory
    if kill_switch_active() or not _flag("ENABLE"):
        return
    factory = getattr(import_module(FACTORY_MODULE), "KVConnectorFactory", None)
    if not callable(getattr(factory, "register_connector", None)):
        raise RuntimeError("SuperLoad requires vLLM's V1 KVConnectorFactory.register_connector API")
    if factory is _registered_factory:
        return
    factory.register_connector(CONNECTOR_NAME, CONNECTOR_MODULE, CONNECTOR_NAME)
    factory.register_connector("SuperLoadHybridConnector", "superload.integrations.hybrid_vllm",
                               "SuperLoadHybridConnector")
    _registered_factory = factory
    _evidence("installed", getpid())


def note_runtime_effective() -> None:
    """Record the first successful KV reload in the owning worker process."""
    global _effective_pid
    pid = getpid()
    if _effective_pid != pid:
        _effective_pid = pid
        _evidence("runtime_effective", pid)
