"""Layer-wise Strata serving reloads on a dedicated Ascend copy stream."""

import ctypes as C
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from threading import Lock
from time import perf_counter_ns

import torch

from ..hardware.device import stage_buffer
from .bidaw import SharedPages


LOGGER = logging.getLogger(__name__)
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
ACL_MEM_LOCATION_TYPE_HOST = 0
ACL_MEM_LOCATION_TYPE_DEVICE = 1


class MemLocation(C.Structure):
    _fields_ = [("id", C.c_uint32), ("type", C.c_int)]


class MemcpyBatchAttr(C.Structure):
    _fields_ = [("dstLoc", MemLocation), ("srcLoc", MemLocation), ("reserved", C.c_uint8 * 16)]


class StrataReload:
    def __init__(self, device, max_layer_bytes, *, host_mapping="auto", shared_pool=False):
        if shared_pool and host_mapping == "staged":
            raise ValueError("Strata shared host pool requires direct host registration")
        self._device = device
        self._max_layer_bytes = max_layer_bytes
        self._host_mapping = host_mapping
        self._shared_pool = shared_pool
        self._resources = ExitStack()
        self._mappings = {}
        self._mapping_lock = Lock()
        self._staging = None
        self.backend = "ascend-h2d"
        handle = C.c_void_p
        device.lib.aclrtGetCurrentContext.argtypes = [C.POINTER(handle)]
        device.lib.aclrtSetCurrentContext.argtypes = [handle]
        device.lib.aclrtMemcpyAsync.argtypes = [handle, C.c_size_t, handle, C.c_size_t, C.c_int, handle]
        self._batch_copy = getattr(device.lib, "aclrtMemcpyBatchAsync", None)
        if self._batch_copy is not None:
            addresses = C.POINTER(handle)
            sizes = C.POINTER(C.c_size_t)
            self._batch_copy.argtypes = [addresses, sizes, addresses, sizes, C.c_size_t,
                                         C.POINTER(MemcpyBatchAttr), sizes, C.c_size_t, sizes, handle]
            self._batch_attr = MemcpyBatchAttr(MemLocation(device.device, ACL_MEM_LOCATION_TYPE_DEVICE),
                                               MemLocation(0, ACL_MEM_LOCATION_TYPE_HOST))
        self._context = handle()
        device.call("aclrtGetCurrentContext", C.byref(self._context))
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="strata-h2d")

    def submit_layers(self, path, layers, after):
        events = {name: Future() for name in layers}
        done = self._worker.submit(self._submit, path, layers, after, events)
        return events, done

    def _mapping(self, path):
        with self._mapping_lock:
            return self._open_mapping(path)

    def _open_mapping(self, path):
        if path not in self._mappings:
            with ExitStack() as resources:
                memory = SharedPages(None, path=path)
                resources.callback(memory.close)
                pinned = self._host_mapping != "staged"
                if pinned:
                    try:
                        resources.enter_context(self._device.register_host(
                            memory.address, len(memory.mapping)))
                    except (AttributeError, RuntimeError) as error:
                        if self._shared_pool or self._host_mapping == "mapped":
                            raise
                        pinned = False
                        LOGGER.warning("Strata could not pin the host cache; using pinned staging: %s", error)
                if not pinned and self._staging is None:
                    self._staging = stage_buffer(self._resources, self._device, self._max_layer_bytes, pinned=True)
                self._mappings[path] = (memory.address, pinned)
                self._resources.enter_context(resources.pop_all())
        return self._mappings[path]

    def copy_to_pool(self, path, stream, spans):
        host, pinned = self._mapping(path)
        if not pinned:
            raise RuntimeError("Strata pooled write-back requires registered host memory")
        try:
            for offset, source, size in spans:
                self._device.call("aclrtMemcpyAsync", host + offset, size, source, size,
                                  ACL_MEMCPY_DEVICE_TO_HOST, stream.npu_stream)
        except BaseException:
            stream.synchronize()
            raise

    def _submit(self, path, layers, after, events):
        stream = None
        try:
            self._device.call("aclrtSetCurrentContext", self._context)
            if not hasattr(self, "_stream"):
                # Submit ACL copies and torch event records in the same host order.
                self._stream = torch.npu.SyncLaunchStream(device=self._device.device)
            stream = self._stream
            host, pinned = self._mapping(path)
            self.backend = "ascend-pinned-h2d" if pinned else "ascend-staged-h2d"
            stream.wait_event(after)
            previous = None
            for name, spans in layers.items():
                if not pinned:
                    if previous is not None:
                        previous.synchronize()
                    spans = self._stage_layer(host, spans)
                else:
                    spans = [(host + offset, destination, size) for offset, destination, size in spans]
                self._copy_layer(stream.npu_stream, spans)
                previous = torch.npu.Event()
                previous.record(stream)
                events[name].set_result(previous)
            if previous is not None:
                previous.synchronize()
            return perf_counter_ns()
        except BaseException as error:
            for future in events.values():
                if not future.done():
                    future.set_exception(error)
            if stream is not None:
                stream.synchronize()
            raise

    def _stage_layer(self, host, spans):
        offsets = {}
        used = 0
        staged = []
        for offset, destination, size in spans:
            key = (offset, size)
            if key not in offsets:
                if used + size > self._max_layer_bytes:
                    raise ValueError("Strata layer exceeds its pinned staging capacity")
                offsets[key] = self._staging.address + used
                C.memmove(offsets[key], host + offset, size)
                used += size
            staged.append((offsets[key], destination, size))
        return staged

    def _copy_layer(self, stream, spans):
        if self._batch_copy is not None and len(spans) > 1:
            count = len(spans)
            sources, destinations, lengths = zip(*spans)
            source = (C.c_void_p * count)(*sources)
            destination = (C.c_void_p * count)(*destinations)
            size = (C.c_size_t * count)(*lengths)
            index = C.c_size_t(0)
            failed = C.c_size_t(-1)
            self._device.call("aclrtMemcpyBatchAsync", destination, size, source, size, count,
                              C.byref(self._batch_attr), C.byref(index), 1, C.byref(failed), stream)
            return
        for source, destination, size in spans:
            self._device.call("aclrtMemcpyAsync", destination, size, source, size,
                              ACL_MEMCPY_HOST_TO_DEVICE, stream)

    def host_address(self, path):
        return self._mappings[path][0]

    def _close(self):
        self._device.call("aclrtSetCurrentContext", self._context)
        self._resources.close()

    def close(self):
        try:
            self._worker.submit(self._close).result()
        finally:
            self._worker.shutdown(wait=True)
