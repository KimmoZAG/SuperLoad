"""Cold capture reads real plane types, skipping KV bytes and page padding."""

import importlib.util
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from macro.qwen35_capture_results import errors
from macro.qwen35_mixed_capture import distance, states


@unittest.skipUnless(importlib.util.find_spec("numpy"), "raw state comparison requires numpy")
class TestCapture(unittest.TestCase):
    def test_bfloat_and_recurrent_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            entry = dict(first_page=0, tokens=4096)
            planes = [[0, "attention", False, [], "torch.bfloat16", 2048],
                      [1, "model.layers.2.gdn", True, [], "torch.bfloat16", 4],
                      [1, "model.layers.2.gdn", True, [], "torch.float32", 8]]
            for rank in (0, 1):
                cfg = folder / f"dynamic-rank{rank}.json"
                cfg.write_text(json.dumps(dict(layout=dict(planes=planes))))
                cfg.with_suffix(".bin").write_bytes(
                    b"skip" * 1024 + struct.pack("<HHff", 0x3f80, 0xc000, 2.5, 4 + rank) + b"padding")
            result = distance(states(folder, entry, 0), states(folder, entry, 1))
            self.assertEqual(result[0]["changed"], 0)
            self.assertEqual(result[0]["reference_sq"], 5)
            self.assertEqual(result[1]["changed"], 1)
            self.assertEqual(result[1]["sse"], 1)
            self.assertEqual(result[1]["reference_sq"], 22.25)
            self.assertEqual(result[1]["layer"], 2)
            cfg.with_suffix(".bin").write_bytes(b"skip")
            with self.assertRaisesRegex(ValueError, "short state"):
                list(states(folder, entry, 1))

    def test_rejects_non_finite_and_layout_drift(self):
        import numpy as np

        left = [(1, "torch.float32", np.array([1.0]))]
        with self.assertRaisesRegex(ValueError, "layout"):
            distance(left, [(2, "torch.float32", np.array([1.0]))])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            distance(left, [(1, "torch.float32", np.array([math.inf]))])


class TestAggregate(unittest.TestCase):
    def test_relative_l2_uses_combined_squared_norm(self):
        dtype = "torch.float32"
        plane = dict(dtype=dtype, sse=0, max_abs=0, count=2, changed=0, reference_sq=2, layer=0)
        a = dict(planes=[plane] * 30)
        b = dict(planes=[plane] * 29 + [dict(plane, layer=38, changed=1, sse=4, max_abs=2)])
        report = errors([a, b], dtype)
        self.assertEqual(report["first_difference"], 38)
        self.assertAlmostEqual(report["relative_l2"], math.sqrt(4 / 120))
        self.assertIsNone(errors([a, a], dtype)["first_difference"])
        with self.assertRaisesRegex(ValueError, "invalid GDN"):
            errors([a], dtype)
