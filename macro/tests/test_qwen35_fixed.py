import gzip
import hashlib
import json
import unittest
from pathlib import Path

from macro.qwen35_fixed_results import metrics, reduce_event


def fixture():
    a, b = "a"*64, "b"*64
    common = dict(wave="0.4918", rank=0, layer=3, lengths=[6210, 71], query=[a]*2, cache=[a]*4)
    base = dict(common, route="fia", outputs=[[a, a], [a, b], [a, a]])
    zero = [0, 0, 0.0]
    fixed = dict(common, width=2048, qlen=[1, 2], mask=None, table=a, live=[a, a],
                 fixed=[[a, a], [b, a], [b, b], [a, a]],
                 differences=[[[2, 1, 0.01], zero], [[3, 2, 0.1], [1, 0, 0.0]], [zero, zero]],
                 versus_live=[zero, zero])
    return fixed, base


class FixedTest(unittest.TestCase):
    def test_observed_address_pinned_repeats(self):
        root = Path(__file__).parents[1] / "diagnostics/qwen35-fixed-fia-20261223"
        hashes = json.loads((root / "identity.json").read_bytes())["files_sha256"]
        raw = (root / "events.json.gz").read_bytes()
        summary = (root / "summary.json").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), hashes["events.json.gz"])
        self.assertEqual(hashlib.sha256(summary).hexdigest(), hashes["summary.json"])
        rows = json.loads(gzip.decompress(raw))
        self.assertEqual(len(rows), 240)
        self.assertEqual(len({(r["wave"], r["rank"], r["layer"]) for r in rows}), 240)
        self.assertTrue(all(r["width"] == 2048 for r in rows))
        self.assertEqual(dict(target=metrics(rows, 0), peer=metrics(rows, 1)), json.loads(summary))
        self.assertEqual(metrics(rows, 0)["changed"], 129)
        self.assertEqual(metrics(rows, 0)["max_abs"], 3.671875)
        self.assertEqual(metrics(rows, 1)["changed"], 0)

    def test_byte_changes_are_not_always_numerical(self):
        e = reduce_event(*fixture())
        self.assertNotIn("a"*64, str(e))
        target = metrics([e], 0)
        self.assertEqual(target["changed_pairs"], 2)
        self.assertEqual(target["compared_values"], 6144)
        self.assertEqual(target["changed_values"], 3)
        self.assertEqual(target["max_abs"], 0.1)
        self.assertEqual(metrics([e], 1)["ordinary_changed"], 1)
        self.assertEqual(metrics([e], 1)["changed"], 0)

    def test_same_input_and_output_are_required(self):
        fixed, base = fixture()
        for key, value in (("layer", 7), ("rank", 1), ("wave", "1.4918"), ("width", 1),
                           ("cache", ["c"*64]*4), ("live", ["c"*64]*2), ("qlen", [2, 3]),
                           ("table", "bad"), ("fixed", []), ("differences", [])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                reduce_event(fixed | {key: value}, base)

    def test_bad_statistics(self):
        for diff in ([0, 0, 0], [4, 5, 1], [2, 0, 1], [1, 1, 0], [1, 1, float("nan")]):
            fixed, base = fixture()
            fixed["differences"][0][0] = diff
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                reduce_event(fixed, base)
