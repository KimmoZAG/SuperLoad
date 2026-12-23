import gzip
import hashlib
import json
import unittest
from pathlib import Path

from macro.qwen35_reference_results import reduce_event, summary


def fixture():
    fields = dict(wave="1.19", layer=3, rank=1, lengths=[2114, 71], query=["q", "p"],
                  cache=list("abcd"), outputs=[["a", "c"], ["b", "c"], ["c", "c"]])
    zeros = [0.0] * 8
    target = dict(maximum=[[1.0]+zeros[1:], zeros, zeros], squared=[[4.0]+zeros[1:], zeros, zeros])
    peer = dict(maximum=[zeros]*3, squared=[zeros]*3)
    return fields | dict(route="fia"), fields | dict(errors=[target, peer])


class ReferenceSummary(unittest.TestCase):
    def test_statistics_and_redaction(self):
        event = reduce_event(*fixture())
        self.assertEqual(set(event), {"wave", "layer", "rank", "errors", "changed"})
        report = summary([event])
        first, second, _ = report["target"]["calls"]
        self.assertEqual(first["rows_above_01"], 1)
        self.assertEqual(first["heads_above_01"], 1)
        self.assertAlmostEqual(first["rmse"], (4/2048)**0.5)
        self.assertEqual(second["rmse"], 0)
        self.assertEqual(report["peer"]["changed"], 0)

    def test_reject_different_input_or_impossible_squared_error(self):
        base, event = fixture()
        with self.assertRaisesRegex(ValueError, "wrong reference"):
            reduce_event(base, event | dict(lengths=[2113, 71]))
        for bad in (0, 257, float("nan")):
            event["errors"][0]["squared"][0][0] = bad
            with self.assertRaisesRegex(ValueError, "invalid head error"):
                reduce_event(base, event)

    def test_reproduce_public_summary(self):
        root = Path(__file__).parents[1] / "diagnostics/qwen35-reference-fia-20261223"
        meta = json.loads((root / "identity.json").read_bytes())
        packed = (root / "events.json.gz").read_bytes()
        raw = (root / "summary.json").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(packed).hexdigest(), meta["files_sha256"]["events.json.gz"])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), meta["files_sha256"]["summary.json"])
        events = json.loads(gzip.decompress(packed))
        self.assertEqual(len(events), 240)
        self.assertEqual(len({(e["wave"], e["rank"], e["layer"]) for e in events}), 240)
        self.assertEqual(summary(events), json.loads(raw))
