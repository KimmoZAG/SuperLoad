import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path


class CacheObservations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).parents[1] / "diagnostics/qwen35-cache-20261223"
        cls.meta = json.loads((root / "identity.json").read_bytes())
        cls.raw = (root / "summary.json").read_bytes().replace(b"\r\n", b"\n")
        cls.result = json.loads(cls.raw)

    def test_sealed_store_and_report(self):
        self.assertEqual(hashlib.sha256(self.raw).hexdigest(), self.meta["files_sha256"]["summary.json"])
        for kind in ("rank0", "rank1", "decisions"):
            self.assertEqual(self.meta["private_log_sha256"][f"cache.{kind}.jsonl"],
                             hashlib.sha256(b"").hexdigest())
        self.assertFalse(self.meta["config"]["write_back"])
        self.assertEqual(self.result["routes"], {"fia": 240})
        self.assertEqual(self.result["source_cache_mismatch"], [])

    def test_within_forward_changes(self):
        rows = self.result["replay_change"]
        self.assertEqual(len(set(map(tuple, rows))), len(rows))
        self.assertTrue(all(r[3] == 0 for r in rows))
        self.assertEqual(Counter((w.split(".")[1], rank) for w, rank, _, _ in rows),
                         {("4918", 0): 8, ("4918", 1): 14, ("19", 0): 4,
                          ("19", 1): 3, ("33", 0): 4, ("33", 1): 7})

    def test_earliest_changed_shards_have_equal_live_inputs(self):
        pairs = [p for group in self.result["comparisons"].values() for p in group]
        self.assertEqual(len(pairs), 18)
        self.assertEqual(sum(p["split"] is not None for p in pairs), 12)
        self.assertEqual(min(p["split"] for p in pairs if p["split"]), 10)
        layers = []
        for p in pairs:
            self.assertEqual(p["scores"], 3)
            self.assertTrue(all(not p["first"][k] for k in ("prefill", "tail", "token2")))
            layer, ranks = p["first"]["token3"]["attention"]
            changed = [r for r in p["first_output_change_by_rank"] if r["layer"] == layer]
            self.assertEqual([r["rank"] for r in changed], ranks)
            for r in changed:
                self.assertTrue(r["route"] and r["query"] and r["cache"] and r["source"])
                self.assertFalse(r["layout"])
            layers.append((layer, len(ranks)))
        self.assertEqual(sum(n for _, n in layers), 25)
        self.assertEqual(Counter(l for l, _ in layers), {3: 15, 11: 2, 27: 1})
