import hashlib
import json
import unittest
from pathlib import Path

from macro.qwen35_intervention_report import order_comparisons, report
from macro.qwen35_intervention_results import audit
from macro.tests.test_qwen35_intervention_results import fixture


class InterventionReportTest(unittest.TestCase):
    def setUp(self):
        self.data = audit(*fixture(), include_text=False)

    def test_reference_and_recovery_are_independent(self):
        before = report(self.data, include_text=False)
        self.assertEqual(before["synthetic/control"]["waves"], 4)
        self.assertEqual(before["synthetic/qkvz"]["matches"], 0)
        example = next(row for row in self.data if row["wave"].endswith(".qkvz"))
        example.update(split=None, output_matches_control=False, first_decode_scores_changed=True)
        example["changed"]["tp0.qkvz"] = 1
        group = report(self.data, include_text=False)["synthetic/qkvz"]
        self.assertEqual(group["regained"], 1)
        self.assertEqual(group["changed_projection"], 1)
        self.assertEqual(group["regained_first_decode_scores"], 0)

    def test_wrong_control(self):
        self.data[0]["output_matches_control"] = False
        with self.assertRaisesRegex(ValueError, "self-consistent"):
            report(self.data, include_text=False)

    def test_repeats_are_paired_by_condition(self):
        rows, _, _ = fixture()
        rows[-1]["requests"][0]["output_sha256"] = "b" * 64
        repeats = order_comparisons(rows, include_text=False)
        self.assertEqual(len(repeats), 9)
        self.assertFalse(repeats["synthetic.153.0.control"]["same_output"])
        self.assertTrue(repeats["synthetic.153.0.control"]["same_first_decode_scores"])
        rows.reverse()
        with self.assertRaisesRegex(ValueError, "repeat order"):
            order_comparisons(rows, include_text=False)

    def test_unpaired_or_incomplete_results(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            report(self.data, include_text=True)
        self.data[-1]["control_split"] = None
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            report(self.data, include_text=False)

    def test_mask(self):
        self.data[0]["changed"]["tp1.expert"] = 1
        with self.assertRaisesRegex(ValueError, "intervention counts"):
            report(self.data, include_text=False)

    def test_contradictory_output(self):
        self.data[1]["split"] = None
        with self.assertRaisesRegex(ValueError, "different split"):
            report(self.data, include_text=False)
        self.data[1]["output_matches_control"] = 0
        with self.assertRaisesRegex(ValueError, "comparison flag"):
            report(self.data, include_text=False)

    def test_device_summary(self):
        path = Path(__file__).resolve().parents[1] / "diagnostics" / "qwen35-intervention-20261222"
        identity = json.loads((path / "identity.json").read_bytes())
        raw = (path / "report.json").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), identity["public_report_sha256"])
        archived = json.loads(raw)
        self.assertEqual(len(archived["mixed"]), 64)
        self.assertEqual(len(archived["repeats"]), 39)
        self.assertEqual(report(archived["mixed"], include_text=True), archived["summary"])
