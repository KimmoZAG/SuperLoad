"""Layer-wise page-first transfer with Ascend AIV scatter or a CPU test backend."""

import ctypes as C
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

from ..hardware.device import Ascend, stage_buffer
from .bidaw import SharedPages


LOGGER = logging.getLogger(__name__)
MAX_SPANS = 4096
AIV_BLOCKS = 2
ACL_HOST_REG_MAPPED = 0x2
ACL_HOST_REG_PINNED = 0x10000000


class StrataDevice:
    def __init__(self, device, max_layer_bytes, *, library=None, host_mapping="auto"):
        self.device = device
        self._ascend = isinstance(device, Ascend)
        self._stack = ExitStack()
        self._mappings = {}
        self.backend = "cpu"
        if self._ascend:
            library = library or os.environ.get("SUPERLOAD_STRATA_SCATTER_LIBRARY")
            if not library:
                library = Path("build/scatter/lib/libsuperload_scatter.so")
            self._launch = C.CDLL(os.fspath(library)).aclrtlaunch_superload_scatter
            pointer = C.c_void_p
            self._launch.argtypes = [C.c_uint32, pointer, pointer, pointer, C.c_uint32]
            self._launch.restype = C.c_uint32
            device.lib.aclrtGetCurrentContext.argtypes = [C.POINTER(pointer)]
            device.lib.aclrtSetCurrentContext.argtypes = [pointer]
            self._context = pointer()
            device.call("aclrtGetCurrentContext", C.byref(self._context))
            self._host_mapping = host_mapping
            self._max_layer_bytes = max_layer_bytes
            self.backend = "ascend-aiv"
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="strata-h2d")

    def submit_layers(self, path, layers):
        return {name: self._executor.submit(self._copy, path, spans)
                for name, spans in layers.items()}

    def _initialize(self):
        device = self.device
        device.call("aclrtSetCurrentContext", self._context)
        self._descriptors = (C.c_uint64 * (MAX_SPANS * 3))()
        pointer = C.c_void_p
        device.lib.aclrtCreateStream.argtypes = [C.POINTER(pointer)]
        device.lib.aclrtDestroyStream.argtypes = [pointer]
        device.lib.aclrtSynchronizeStream.argtypes = [pointer]
        with ExitStack() as stack:
            self._table = stack.enter_context(device.allocate(C.sizeof(self._descriptors)))
            self._stream = pointer()
            device.call("aclrtCreateStream", C.byref(self._stream))
            stack.callback(device.call, "aclrtDestroyStream", self._stream)
            self._stack.enter_context(stack.pop_all())

    def _mapping(self, path):
        if path in self._mappings:
            return self._mappings[path]
        memory = SharedPages(None, path=path)
        with ExitStack() as stack:
            stack.callback(memory.close)
            mapped = None
            if self._ascend:
                if not self._mappings:
                    self._initialize()
                if self._host_mapping != "staged":
                    try:
                        mapped = self._register(memory, stack)
                    except (AttributeError, RuntimeError) as error:
                        if self._host_mapping == "mapped":
                            raise
                        LOGGER.warning("Strata host mapping unavailable, using staged AIV transfer: %s", error)
                if mapped is None and not hasattr(self, "_staging"):
                    self._staging = stage_buffer(self._stack, self.device, self._max_layer_bytes, pinned=True)
                    self._payload = self._stack.enter_context(self.device.allocate(self._max_layer_bytes))
                self.backend = "ascend-mapped-aiv" if mapped is not None else "ascend-staged-aiv"
            self._mappings[path] = memory.address, mapped
            self._stack.enter_context(stack.pop_all())
        return self._mappings[path]

    def _register(self, memory, resources):
        device = self.device
        device.lib.aclrtHostRegisterV2.argtypes = [C.c_void_p, C.c_uint64, C.c_uint32]
        device.lib.aclrtHostUnregister.argtypes = [C.c_void_p]
        device.lib.aclrtHostGetDevicePointer.argtypes = [C.c_void_p, C.POINTER(C.c_void_p), C.c_uint32]
        with ExitStack() as registration:
            device.call("aclrtHostRegisterV2", memory.address, len(memory.mapping),
                        ACL_HOST_REG_PINNED | ACL_HOST_REG_MAPPED)
            registration.callback(device.call, "aclrtHostUnregister", memory.address)
            mapped = C.c_void_p()
            device.call("aclrtHostGetDevicePointer", memory.address, C.byref(mapped), 0)
            if mapped.value is None:
                raise RuntimeError("Ascend returned a null mapped host address")
            resources.enter_context(registration.pop_all())
        return mapped.value

    def _copy(self, path, spans):
        host, mapped = self._mapping(path)
        if not self._ascend:
            for offset, destination, size in spans:
                self.device.upload(destination, host + offset, size)
            return perf_counter_ns()
        if any((offset | destination | size) % 32 for offset, destination, size in spans):
            raise ValueError("Strata AIV requires 32-byte-aligned transfer spans")
        for start in range(0, len(spans), MAX_SPANS):
            self._copy_ranges(host, mapped, spans[start:start + MAX_SPANS])
        return perf_counter_ns()

    def _copy_ranges(self, host, mapped, spans):
        device = self.device
        packed = {}
        size_used = 0
        for index, (offset, destination, size) in enumerate(spans):
            source = offset
            if mapped is None:
                key = offset, size
                if key not in packed:
                    if size_used + size > self._max_layer_bytes:
                        raise ValueError("Strata layer exceeds its transfer staging budget")
                    packed[key] = size_used
                    C.memmove(self._staging.address + size_used, host + offset, size)
                    size_used += size
                source = packed[key]
            entry = index * 3
            self._descriptors[entry:entry + 3] = source, destination, size
        payload = mapped
        if payload is None:
            payload = self._payload
            device.upload(payload, self._staging.address, size_used)
        device.upload(self._table, C.addressof(self._descriptors),
                      len(spans) * 3 * C.sizeof(C.c_uint64))
        status = self._launch(min(AIV_BLOCKS, len(spans)), self._stream, payload, self._table, len(spans))
        device.call("aclrtSynchronizeStream", self._stream)
        if status:
            raise RuntimeError(f"Strata AIV scatter launch failed with status {status}")

    def host_address(self, path):
        return self._mappings[path][0]

    def _close(self):
        if self._ascend and self._mappings:
            self.device.call("aclrtSetCurrentContext", self._context)
        self._stack.close()

    def close(self):
        try:
            self._executor.submit(self._close).result()
        finally:
            self._executor.shutdown(wait=True)
