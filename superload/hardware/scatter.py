"""Stage page-first KV in HBM, then distribute the spans on the device."""

import ctypes as C
from contextlib import ExitStack
from os import fspath


_ALIGNMENT = 32
_MAX_SPANS = 4096
_MAX_CORES = 32
_ENTRY_BYTES = 3 * C.sizeof(C.c_uint64)


class DeviceScatter:
    """A single-writer staging area for an already initialized Ascend context."""

    def __init__(self, device, library, page_bytes, pages, *, async_copy=False, source_pinned=False):
        self._device = device
        self._page_bytes = page_bytes
        self._pages = pages
        self._async_copy = async_copy
        self._source_pinned = source_pinned
        self._host_table_type = C.c_uint64 * (_MAX_SPANS * 3)
        self._launch = C.CDLL(fspath(library)).aclrtlaunch_superload_scatter
        handle = C.c_void_p
        self._launch.argtypes = [C.c_uint32, handle, handle, handle, C.c_uint32]
        self._launch.restype = C.c_uint32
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
            self._table = stack.enter_context(self._device.allocate(_MAX_SPANS * _ENTRY_BYTES))
            if self._async_copy:
                descriptors = stack.enter_context(self._device.allocate_host(_MAX_SPANS * _ENTRY_BYTES))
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

    def upload(self, source, pages):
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
                self._upload_group(source, group)
                source += sum(size for spans in group for _, size in spans)
        except BaseException:
            # Failed work may still reference the scratch allocation. Leave it unused
            # until close, and let future chunks take the original copy path.
            self._usable = False
            raise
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

    def _upload_group(self, source, group):
        offset = 0
        spans = []
        for page in group:
            for address, size in page:
                spans.append((offset, address, size))
                offset += size
        if len(spans) == 1:
            self._device.upload(spans[0][1], source, offset)
            return

        # Put the longest spans first so the round-robin work split distributes them.
        spans.sort(key=lambda span: span[2], reverse=True)
        for index, span in enumerate(spans):
            start = index * 3
            self._host_table[start:start + 3] = span

        table = C.addressof(self._host_table)
        table_bytes = len(spans) * _ENTRY_BYTES
        try:
            if self._async_copy:
                if not self._source_pinned:
                    C.memmove(self._host_payload, source, offset)
                    source = self._host_payload
                self._device.call("aclrtMemcpyAsync", self._payload, offset, source, offset, 1, self._stream)
                self._device.call("aclrtMemcpyAsync", self._table, table_bytes, table, table_bytes, 1, self._stream)
            else:
                self._device.upload(self._payload, source, offset)
                self._device.upload(self._table, table, table_bytes)
            status = self._launch(min(_MAX_CORES, len(spans)), self._stream, self._payload, self._table, len(spans))
        finally:
            self._synchronize()
        if status:
            raise RuntimeError(f"superload_scatter launch returned {status}")
