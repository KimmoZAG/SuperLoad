"""Validate the dense reference against CPU float64 SDPA on synthetic inputs."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn.functional import scaled_dot_product_attention

from macro.qwen35_results import require


def smoke():
    with patch.dict(sys.modules, {"vllm_ascend.worker.worker": SimpleNamespace(NPUWorker=object)}):
        from macro.qwen35_reference_worker import dense, compare

    generator = torch.Generator().manual_seed(42)
    for length in (71, 2114, 6210):
        q = torch.randn(8, 256, generator=generator).bfloat16()
        k, v = torch.randn(2, length, 1, 256, generator=generator).bfloat16()
        actual = dense(q, k, v, 1/16)
        # Each query is the last position, so every key is visible.
        expected = scaled_dot_product_attention(
            q.double()[:, None, :], k.double().transpose(0, 1).expand(8, -1, -1),
            v.double().transpose(0, 1).expand(8, -1, -1)).squeeze(1)
        torch.testing.assert_close(actual.double(), expected, rtol=1e-5, atol=1e-6)
        changed = actual.clone()
        changed[4, 0] += 1
        error = compare([actual, actual, changed], actual)
        require(sum(error["maximum"][0]) == 0 and error["maximum"][2][4] > .99,
                "expected an isolated head change")


if __name__ == "__main__":
    smoke()
    print("CPU FP32 reference passed float64 SDPA checks for all three lengths")
