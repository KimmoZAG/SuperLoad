import json
import unittest
from macro.qwen35_capacity import ROOT, validate


class CapacityTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "projections.json").read_bytes())
        self.case = self.data["projections"][3]
        self.run = self.case["arms"]["adaptive/lru"]

    def test_archive(self):
        validate(self.data)
        self.assertEqual(len(self.data["projections"]), 9)
        self.assertEqual(self.run["steady"]["reads"], 857)
        self.assertEqual(self.case["arms"]["second_touch/lru"]["steady"]["tokens"], 4454400)

    def test_population(self):
        self.run["steady"]["requests"] -= 1
        with self.assertRaisesRegex(ValueError, "population"):
            validate(self.data)

    def test_unbalanced_writes(self):
        self.run["fill"]["write_mib"] += 1
        with self.assertRaisesRegex(ValueError, "storage"):
            validate(self.data)

    def test_missing_negative_result(self):
        del self.case["arms"]["always/lfu"]
        with self.assertRaisesRegex(ValueError, "arm"):
            validate(self.data)

    def test_impossible_hit(self):
        self.run["steady"]["reads"] = self.run["steady"]["candidates"] + 1
        with self.assertRaisesRegex(ValueError, "request counters"):
            validate(self.data)
