"""CPU-only checks for the published TP2 diagnostic, including failure cases."""

import gzip
import hashlib
import json
import unittest
from pathlib import Path

from macro import qwen35_decode_results as decode
from macro import qwen35_gdn_results as gdn
from macro import qwen35_path_results as path

ROOT = Path(__file__).resolve().parents[1] / "diagnostics" / "qwen35-decode-20261220"


def archive(name):
    return json.loads(gzip.decompress((ROOT / f"{name}.json.gz").read_bytes()))


class TestDiagnostic(unittest.TestCase):
    def check_report(self, name, report):
        expected = json.loads((ROOT / f"{name}-summary.json").read_bytes())
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), expected)

    def test_hashes_and_service_counts(self):
        meta = json.loads((ROOT / "identity.json").read_bytes())
        self.assertEqual(len(meta["files_sha256"]), 6)
        for name, sig in meta["files_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), sig)
        a, b, c = map(archive, ("decode", "gdn", "path"))
        for name, d in zip(("decode", "probe", "path", "width"), (a, b, c, c["width"]), strict=True):
            self.assertEqual(meta["completed_http"][name], sum(len(r["requests"]) for r in d["rows"]))
            for k in ("options", "jobs", "manifest"):
                self.assertEqual(a[k], d[k])

    def test_every_pair_and_step(self):
        data = archive("decode")
        result = decode.summary(data)
        self.check_report("decode", result)
        diffs = result["shared"]["divergences"] + result["single"]["divergences"]
        self.assertEqual(sum(d["token"] > 1 for d in diffs), 25)
        self.assertEqual([d["record"] for d in diffs if d["read"]], [137, 137])
        data["workers"][0].pop()
        with self.assertRaisesRegex(ValueError, "unpaired"):
            decode.summary(data)

    def test_operator_grid_and_negative_control(self):
        data = archive("gdn")
        self.check_report("gdn", gdn.summary(data))
        data["operators"][0][0]["output"]["count"] = 0
        with self.assertRaises(ValueError):
            gdn.summary(data)

    def test_layer_signatures_and_targets(self):
        data = archive("path")
        result = path.summary(data, archive("gdn"))
        self.check_report("path", result)
        self.assertEqual(len(result["target"]), 8)
        self.assertTrue(all(v["read"] and v["first_difference"] is None for v in result["target"]))
        self.assertTrue(all(v["same_scores_as_control"] for v in result["paths"].values()))
        projection = result["projection"]
        self.assertEqual(len(projection["grid"]), 19)
        self.assertEqual(projection["grid"]["71"]["exact"], 16)
        self.assertEqual(projection["grid"]["886"]["exact"], 0)
        self.assertEqual(projection["grid"]["886"]["changed_range"], [4, 9])
        self.assertTrue(all(v["matches_prior_path"] and v["replay_matches_live"] and
                            v["singleton_matches_alone"] and v["same_scores_as_path"]
                            for v in projection["live"].values()))

    def test_changed_observed_order(self):
        data = archive("path")
        entry = next(e for e in data["paths"][0] if len(e["requests"]) == 2)
        entry["requests"].reverse()
        with self.assertRaisesRegex(ValueError, "observed execution"):
            path.validate(data)

    def test_unrelated_projection(self):
        data = archive("path")
        data["width"]["grid"][1][-1]["live"]["actual"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "wrong live projection"):
            path.summary(data, archive("gdn"))
