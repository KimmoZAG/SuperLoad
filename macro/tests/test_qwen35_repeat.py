import hashlib
import json
import unittest
from pathlib import Path

from macro.qwen35_repeat_replay import schedule
from macro.qwen35_repeat_results import FIELDS, compare, differences


def frames():
    return {i: [{key: "a" for key in FIELDS} for _ in range(2)] for i in range(2, 17)}


class TestDecodeRepeats(unittest.TestCase):
    def test_common_history_is_inclusive(self):
        a, b = frames(), frames()
        b[5][1]["12.partial"] = "b"
        b[5][0]["13.partial"] = "c"
        b[6][1]["0.reduced"] = "b"
        self.assertEqual(differences(a, b, 5), {"partial": [5, 12, [1]]})
        self.assertEqual(differences(a, b, 1), {})
        self.assertIn("reduced", differences(a, b, None))

    def test_expert_order_is_not_a_set_change(self):
        a, b = frames(), frames()
        for rank in (0, 1):
            b[2][rank]["7.ids"] = "b"
        self.assertEqual(differences(a, b, None), {"ids": [2, 7, [0, 1]]})

    def test_same_scores_and_different_greedy_digest(self):
        a = dict(output_sha256="a", top=[[["token", 0.0]]] * 16)
        with self.assertRaisesRegex(ValueError, "disagreement"):
            compare(a, dict(a, output_sha256="b"))
        b = dict(a, top=[[["token", -0.1]]] * 16)
        self.assertEqual(compare(a, b), dict(scores=1, split=None))

    def test_repeat_blocks(self):
        waves = list(schedule())
        self.assertEqual(len(set(wave for wave, *_ in waves)), 48)
        for i in range(0, len(waves), 3):
            block = waves[i:i + 3]
            self.assertEqual(len({key for _, key, _ in block}), 1)
            self.assertEqual({mode for _, _, mode in block}, {"single", "trace", "plain"})

    def test_archive(self):
        path = Path(__file__).resolve().parents[1] / "diagnostics" / "qwen35-repeat-20261222"
        raw = (path / "comparisons.json").read_bytes().replace(b"\r\n", b"\n")
        info = json.loads((path / "identity.json").read_bytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(), info["files_sha256"]["comparisons.json"])
        groups = json.loads(raw)
        self.assertEqual(set(groups), {"4918", "19", "33", "153"})
        for key, value in groups.items():
            self.assertEqual(len(value["controls"]), 4)
            for arm, pairs in value["repeated"].items():
                self.assertEqual(len(pairs), 6)
                if arm == "single":
                    self.assertTrue(all(p["split"] is None for p in pairs))
                if arm == "trace":
                    for pair in pairs:
                        if key != "153":
                            first = pair["first"]
                            self.assertEqual(first["input"][0], 3)
                            self.assertLess(first["input"][:2], first["set"][:2])
                            self.assertEqual(first["input"][:2], first["partial"][:2])
                        for token, layer, ranks in pair["first"].values():
                            self.assertTrue(2 <= token <= (pair["split"] or 16))
                            self.assertTrue(0 <= layer < 40)
                            self.assertIn(ranks, ([0], [1], [0, 1]))
