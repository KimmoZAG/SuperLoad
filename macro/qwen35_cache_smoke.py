"""Exercise the eager probe on a permuted BF16 CPU cache, without vLLM."""

import io
import json
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from macro.qwen35_results import require


def smoke():
    mock = {"vllm_ascend.worker.worker": NS(NPUWorker=object)}
    with patch.dict(sys.modules, mock):
        from macro.qwen35_cache_worker import CacheWorker

    worker = CacheWorker()
    worker.cache_log = io.StringIO()
    worker.history = {}
    worker.event = dict(requests=["target", "peer"])
    worker.wave, worker.rank = "cpu", 0
    md = NS(attn_state=NS(name="DecodeOnly"), seq_lens_list=[10, 3],
            seq_lens=torch.tensor([10, 3]), block_tables=torch.tensor([[2, 0, 3], [1, -1, -1]]))
    # Deliberately use non-contiguous slices and fill unused tail rows.
    source = torch.arange(13*2*4).reshape(13, 2, 4).to(torch.bfloat16)
    cache = torch.full((4, 4, 2, 1, 4), -1, dtype=source.dtype)
    for i, n in enumerate((2, 0, 3)):
        count = min(4, 10-4*i)
        cache[n, :count] = source[4*i:4*i+count].unsqueeze(2)
    cache[1, :3] = source[10:].unsqueeze(2)
    impl = NS(key_cache=cache[:, :, 0], value_cache=cache[:, :, 1])
    query = source[[9, 12], :1]
    for layer, route in ((3, "pa"), (7, "fia")):
        for worker.step, rows in enumerate(([0, 1, 2, 3], [4, 5, 6, 7], [8, 10, 11], [9, 12]), 1):
            worker.observe_input(layer)(None, (None, *source[rows].unbind(1)))
        calls = []

        def kernel(*args):
            calls.append(args)
            target = args[2 if route == "pa" else 4]
            target.copy_(args[0] + 1)
            return target

        output = torch.empty_like(query)
        args = (query, md, output) if route == "pa" else (query, None, None, md, output, cache)
        result = worker.wrap(impl, layer, route, kernel)(*args)
        require(result is output and torch.equal(result, query+1), "wrong live output")
        require(len(calls) == 3 and len({a[2 if route == "pa" else 4].data_ptr() for a in calls}) == 3,
                "output buffers aliased")
        event = json.loads(worker.cache_log.getvalue().splitlines()[-1])
        require(event["source"] == event["cache"] and event["route"] == route, "KV mapping failed")
        require(all(x == event["outputs"][0] for x in event["outputs"]), "unstable CPU stub")


if __name__ == "__main__":
    smoke()
    print("BF16 cache mapping and both call signatures passed on CPU")
