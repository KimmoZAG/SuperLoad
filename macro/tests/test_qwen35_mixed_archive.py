"""Recompute the published mixed replay without vLLM, model weights or TP2 hardware."""

import gzip
import hashlib
import json
import math
import unittest
from pathlib import Path

from macro import qwen35_capture_results as capture
from macro import qwen35_mixed_results as mixed


ROOT = Path(__file__).resolve().parents[1] / "diagnostics"
CURRENT = ROOT / "qwen35-mixed-20261219"
PRIOR = ROOT / "qwen35-writeback-20261218" / "snapshot-digests.json"


def read(name):
    data = (CURRENT / name).read_bytes()
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


def sha(path):
    data = path.read_bytes()
    if path.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


class TestMixedArchive(unittest.TestCase):
    def test_gdn_reduction_retains_small_planes_in_both_rank_orders(self):
        # Compute the expected total as an integer before rounding to binary64.
        dominant = 2**54
        total = float(dominant + 59)
        for key, ratio in (("sse", total / 60), ("reference_sq", 60 / total)):
            with self.subTest(key=key):
                ranks = [dict(planes=[
                    dict(dtype="torch.float32", layer=i, changed=1, count=1,
                         reference_sq=1.0, sse=1.0, max_abs=1.0)
                    for i in range(30)]) for _ in range(2)]
                first = ranks[0]["planes"][0]
                first[key] = float(dominant)
                if key == "sse":
                    first["max_abs"] = math.sqrt(dominant)
                for order in (ranks, ranks[::-1]):
                    result = capture.errors(order, "torch.float32")
                    self.assertEqual(result["relative_l2"], math.sqrt(ratio))

    def test_files(self):
        info = read("identity.json")
        self.assertEqual(sha(PRIOR), info["prior_snapshot_sha256"])
        for name, digest in info["files_sha256"].items():
            with self.subTest(name=name):
                self.assertEqual(sha(CURRENT / name), digest)

    def test_sealed_replay_and_reference_choice(self):
        data = read("measurements.json.gz")
        summary = mixed.summary(data)
        summary["snapshot_matches"] = mixed.snapshots(
            data, read("snapshot-digests.json"), json.loads(PRIOR.read_bytes()))
        self.assertEqual(read("summary.json"), summary)
        runs = [v for name in ("bench", "confirm") for v in summary[name].values()]
        self.assertEqual(sum(v["by_group"]["read"]["n"] for v in runs), 86)
        self.assertEqual(sum(v["by_group"]["read"]["full"] for v in runs), 78)
        self.assertEqual(sum(p["read_serial"]["full"] for v in runs for p in v["passes"]), 86)
        self.assertEqual(sum(p["probe_serial"]["full"] for v in runs for p in v["passes"]), 12)

    def test_cold_writes_against_serial_store(self):
        raw = read("capture.json.gz")
        base = read("measurements.json.gz")
        serial = read("snapshot-digests.json")
        summary = capture.summary(raw, base, serial)
        self.assertEqual(read("capture-summary.json"), summary)
        self.assertEqual(len(summary["common"]), 8)
        for name in ("shared", "single"):
            self.assertEqual(summary[name]["gdn_exact"], 2)
        key = next(iter(raw["single"]["snapshots"]))
        raw["single"]["snapshots"][key][0]["planes"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete snapshot"):
            capture.summary(raw, base, serial)
