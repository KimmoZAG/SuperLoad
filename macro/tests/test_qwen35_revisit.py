import json
import unittest
from macro.qwen35_revisit import RESULT, TRACE, profile


def row(n=4097, time=0):
    return dict(timestamp=time, input_length=n, hash_ids=[1] * ((n + 15) // 16))


class RevisitTest(unittest.TestCase):
    def test_requires_a_suffix_and_a_full_prefix(self):
        different = row()
        different["hash_ids"][0] = 2
        result = profile([row(), row(4096), different, row(6150)])
        self.assertEqual(result["total"]["candidates"], 3)
        self.assertEqual(result["total"]["once"], 1)
        self.assertEqual(result["total"]["median_rows"], 3)

    def test_sorted_and_overlapping_alternatives(self):
        result = profile([row(6150, 2), row(4096, 0), row(6144, 1), row(14000, 1.5)])
        self.assertEqual(result["skipped"], 1)
        self.assertEqual(result["by_tokens"]["4096"]["multiple"], 1)
        self.assertEqual(result["by_tokens"]["6144"]["median_rows"], 2)

    def test_horizon_and_empty_group(self):
        self.assertIsNone(profile([row(300)])["total"]["median_rows"])
        result = profile([row()] + [row(200)] * 31 + [row()])
        self.assertEqual(result["total"]["next_within"]["32"], 1)
        with self.assertRaises(ValueError):
            profile([dict(row(), hash_ids=[1])])

    def test_archive_balances(self):
        data = json.loads(RESULT.read_bytes())
        self.assertEqual((data["sha256"], data["rows"], data["skipped"]), (TRACE, 43058, 818))
        for measure in ("candidates", "never", "once", "multiple"):
            self.assertEqual(
                data["total"][measure], sum(group[measure] for group in data["by_tokens"].values())
            )
        for group in [data["total"], *data["by_tokens"].values()]:
            self.assertEqual(
                group["candidates"], sum(group[k] for k in ("never", "once", "multiple"))
            )
            counts = list(group["next_within"].values())
            self.assertEqual(counts, sorted(counts))
            self.assertLessEqual(counts[-1], group["once"] + group["multiple"])
