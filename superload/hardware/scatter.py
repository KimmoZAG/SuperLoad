"""Scatter page-first KV from mapped DRAM or HBM staging on the device."""

import ctypes as C
from contextlib import ExitStack
from os import fspath


_ALIGNMENT = 32
_MAX_SPANS = 4096
_MAX_CORES = 32
_ENTRY_BYTES = 3 * C.sizeof(C.c_uint64)
_PAIR_ENTRY_BYTES = 4 * C.sizeof(C.c_uint64)


class DeviceScatter:
    """A single-writer staging area for an already initialized Ascend context."""

    def __init__(self, device, library, page_bytes, pages, *, async_copy=False, source_pinned=False):
        self._device = device
        self._page_bytes = page_bytes
        self._pages = pages
        self._async_copy = async_copy
        self._source_pinned = source_pinned
        self._host_table_type = C.c_uint64 * (_MAX_SPANS * 4)
        kernels = C.CDLL(fspath(library))
        self._launch = kernels.aclrtlaunch_superload_scatter
        self._launch_pair = getattr(kernels, "aclrtlaunch_superload_scatter_pair", None)
        handle = C.c_void_p
        self._launch.argtypes = [C.c_uint32, handle, handle, handle, C.c_uint32]
        self._launch.restype = C.c_uint32
        if self._launch_pair is not None:
            self._launch_pair.argtypes = self._launch.argtypes
            self._launch_pair.restype = self._launch.restype
        device.lib.aclrtCreateStream.argtypes = [C.POINTER(handle)]
        device.lib.aclrtDestroyStream.argtypes = [handle]
        device.lib.aclrtSynchronizeStream.argtypes = [handle]
        device.lib.aclrtSynchronizeDevice.argtypes = []
        if async_copy:
            device.lib.aclrtMemcpyAsync.argtypes = [handle, C.c_size_t, handle, C.c_size_t, C.c_int, handle]
        self._stream = handle()
        self._resources = ExitStack()
        self._usable = False
        self._drain_error = None

    def __enter__(self):
        with ExitStack() as stack:
            self._payload = stack.enter_context(self._device.allocate(self._page_bytes * self._pages))
            self._table = stack.enter_context(self._device.allocate(_MAX_SPANS * _PAIR_ENTRY_BYTES))
            if self._async_copy:
                descriptors = stack.enter_context(self._device.allocate_host(_MAX_SPANS * _PAIR_ENTRY_BYTES))
                if not self._source_pinned:
                    payload = stack.enter_context(self._device.allocate_host(self._page_bytes * self._pages))
                    self._host_payload = payload.address
                self._host_table = self._host_table_type.from_address(descriptors.address)
            else:
                self._host_table = self._host_table_type()
            self._device.call("aclrtCreateStream", C.byref(self._stream))
            stack.callback(self._device.call, "aclrtDestroyStream", self._stream)
            self._resources = stack.pop_all()
        self._usable = True
        return self

    def __exit__(self, *exc):
        self._usable = False
        self._resources.close()

    def upload(self, source, pages, *, mapped_source=None):
        """Return False for a chunk that must use the ordinary host scatter path."""
        if not self._usable or any(address % _ALIGNMENT or size % _ALIGNMENT
                                   for spans in pages for address, size in spans):
            return False
        groups = []
        begin = spans_used = 0
        for end, spans in enumerate(pages):
            if len(spans) > _MAX_SPANS:
                return False
            if spans_used + len(spans) > _MAX_SPANS or end - begin == self._pages:
                groups.append(pages[begin:end])
                begin, spans_used = end, 0
            spans_used += len(spans)
        groups.append(pages[begin:])

        try:
            for group in groups:
                self._upload_group(source, group, mapped_source)
                size = sum(size for spans in group for _, size in spans)
                source += size
                if mapped_source is not None:
                    mapped_source += size
        except BaseException:
            # Failed work may still reference the scratch allocation. Leave it unused
            # until close, and let future chunks take the original copy path.
            self._usable = False
            raise
        return True

    @property
    def can_share(self):
        return self._usable and self._launch_pair is not None

    def upload_shared(self, source, first, second, *, mapped_source=None):
        if not self.can_share:
            return False
        self.check_completion()
        if not 0 < len(first) == len(second) <= self._pages:
            return False
        offset = 0
        spans = []
        for left, right in zip(first, second, strict=True):
            if not left or len(left) != len(right) or len(spans) + len(left) > _MAX_SPANS:
                return False
            page_start = offset
            for (dst1, size), (dst2, other_size) in zip(left, right, strict=True):
                if size != other_size or dst1 % _ALIGNMENT or dst2 % _ALIGNMENT or size % _ALIGNMENT:
                    return False
                spans.append((offset, dst1, dst2, size))
                offset += size
            if offset - page_start != self._page_bytes:
                return False

        self._scatter_host_spans(source, mapped_source, offset, spans, paired=True)
        return True

    def copy(self, source, target):
        """Scatter device-resident ranges without going back through the host."""
        self.check_completion()
        spans = [(left, right, size) for (left, size), (right, width) in zip(source, target, strict=True)
                 if size == width]
        if (not self._usable or len(spans) != len(source) or not 0 < len(spans) <= _MAX_SPANS
                or any(value % _ALIGNMENT for span in spans for value in span)):
            return False
        base = min(left for left, _, _ in spans)
        for index, (left, right, size) in enumerate(spans):
            start = index * 3
            self._host_table[start:start + 3] = (left - base, right, size)
        table_bytes = len(spans) * _ENTRY_BYTES
        self._device.upload(self._table, C.addressof(self._host_table), table_bytes)
        try:
            status = self._launch(min(_MAX_CORES, len(spans)), self._stream, base, self._table, len(spans))
        finally:
            self._synchronize()
        if status:
            raise RuntimeError(f"superload_scatter device copy returned {status}")
        return True

    def check_completion(self):
        if self._drain_error is not None:
            raise RuntimeError("device scatter could not drain pending writes; reset the device context") from self._drain_error

    def _synchronize(self):
        try:
            self._device.call("aclrtSynchronizeStream", self._stream)
        except RuntimeError:
            try:
                self._device.call("aclrtSynchronizeDevice")
            except RuntimeError as error:
                self._drain_error = error
                self.check_completion()
            raise

    def _upload_group(self, source, group, mapped_source):
        offset = 0
        spans = []
        for page in group:
            for address, size in page:
                spans.append((offset, address, size))
                offset += size
        if len(spans) == 1:
            self._device.upload(spans[0][1], source, offset)
            return

        self._scatter_host_spans(source, mapped_source, offset, spans)

    def _scatter_host_spans(self, source, mapped_source, payload_bytes, spans, *, paired=False):
        # Put the longest spans first so the round-robin work split distributes them.
        spans.sort(key=lambda span: span[-1], reverse=True)
        fields = 4 if paired else 3
        for index, span in enumerate(spans):
            start = index * fields
            self._host_table[start:start + fields] = span

        table = C.addressof(self._host_table)
        count = len(spans)
        table_bytes = count * (_PAIR_ENTRY_BYTES if paired else _ENTRY_BYTES)
        payload = self._payload if mapped_source is None else mapped_source
        launch = self._launch_pair if paired else self._launch
        try:
            if self._async_copy:
                if mapped_source is None:
                    if not self._source_pinned:
                        C.memmove(self._host_payload, source, payload_bytes)
                        source = self._host_payload
                    self._device.call("aclrtMemcpyAsync", payload, payload_bytes, source, payload_bytes, 1, self._stream)
                self._device.call("aclrtMemcpyAsync", self._table, table_bytes, table, table_bytes, 1, self._stream)
            else:
                if mapped_source is None:
                    self._device.upload(payload, source, payload_bytes)
                self._device.upload(self._table, table, table_bytes)
            status = launch(min(_MAX_CORES, count), self._stream, payload, self._table, count)
        finally:
            self._synchronize()
        if status:
            kernel = "superload_scatter_pair" if paired else "superload_scatter"
            raise RuntimeError(f"{kernel} launch returned {status}")
