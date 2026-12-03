"""Compare CANN synchronous and asynchronous QD1 copies from the same pinned buffer."""
import argparse
import ctypes as C
import json
import random
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

from .bench import SIZES, Ascend, require_idle, stage_buffer, summary


def stream_for(device, stack):
    handle, size = C.c_void_p, C.c_size_t
    device.lib.aclrtCreateStream.argtypes = [C.POINTER(handle)]
    device.lib.aclrtDestroyStream.argtypes = [handle]
    device.lib.aclrtSynchronizeStream.argtypes = [handle]
    device.lib.aclrtMemcpyAsync.argtypes = [handle, size, handle, size, C.c_int, handle]
    stream = handle()
    device.call("aclrtCreateStream", C.byref(stream))
    stack.callback(device.call, "aclrtDestroyStream", stream)
    stack.callback(device.call, "aclrtSynchronizeStream", stream)
    return stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    amount_limit = max(SIZES)
    with args.file.open("rb") as handle:
        data = handle.read(amount_limit)
    if len(data) != amount_limit:
        raise ValueError("input file is smaller than the largest transfer")
    result = {"queue_depth": 1, "methods": ["sync", "async_wait"], "samples": [], "summary": {}}
    rng = random.Random(1203)
    sizes = list(SIZES)
    rng.shuffle(sizes)
    require_idle(args.output.parent)
    with ExitStack() as stack:
        device = stack.enter_context(Ascend(0))
        dest = stack.enter_context(device.allocate(amount_limit))
        host = stage_buffer(stack, device, amount_limit, pinned=True)
        host.view[:] = data
        stream = stream_for(device, stack)

        def run(mode, amount):
            start = perf_counter_ns()
            if mode == "sync":
                device.upload(dest, host.address, amount)
            else:
                device.call("aclrtMemcpyAsync", dest, amount, host.address, amount, 1, stream)
                device.call("aclrtSynchronizeStream", stream)
            elapsed = perf_counter_ns() - start
            if device.download(dest, 64) != data[:64] or device.download(dest + amount - 64, 64) != data[amount - 64:amount]:
                raise ValueError(f"invalid device bytes after {mode}")
            return {"elapsed_ns": elapsed, "h2d_ns": elapsed, "read_ns": 0, "bytes": amount}

        for amount in sizes:
            modes = result["methods"]
            for mode in modes:
                for _ in range(3):
                    run(mode, amount)
            for trial in range(30):
                order = list(modes)
                rng.shuffle(order)
                for mode in order:
                    result["samples"].append(run(mode, amount) | {"mode": mode, "round": trial})
            detail = {mode: summary([row for row in result["samples"] if row["mode"] == mode and row["bytes"] == amount])
                      for mode in modes}
            result["summary"][amount] = detail
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(amount, {k: round(m["amortized_gib_s"], 3) for k, m in detail.items()}, flush=True)


if __name__ == "__main__":
    main()
