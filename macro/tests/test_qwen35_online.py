import json
import unittest

from macro.qwen35_online import ROOT, validate


class OnlineTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "placements.json").read_bytes())
        self.rows = self.data["observed"]
        self.early = self.rows["second_touch/lru/256/131"]

    def test_full_matrix(self):
        validate(self.data)
        self.assertEqual(len(self.rows), 45)
        self.assertEqual(self.data["ideal"]["second_touch/lru"]["reads"], 855)
        self.assertEqual(self.rows["second_touch/lru/0/0"]["reads"], 845)
        self.assertEqual(self.rows["second_touch/lru/256/0"]["reads"], 745)
        self.assertEqual(self.early["reads"], 822)
        self.assertEqual(self.rows["adaptive/lru/256/131"]["tokens"], 4349952)

    def test_storage_conservation(self):
        self.early["reclaimed_mib"] += 1
        with self.assertRaisesRegex(ValueError, "storage"):
            validate(self.data)

    def test_reference_cannot_drift(self):
        self.data["ideal"]["adaptive/lru"]["reads"] += 1
        with self.assertRaisesRegex(ValueError, "reference"):
            validate(self.data)

    def test_protect_controls_and_unfavorable_rows(self):
        self.rows.pop("always/lru/1024/131")
        with self.assertRaisesRegex(ValueError, "matrix"):
            validate(self.data)

    def test_no_async_counters_in_sync(self):
        self.rows["second_touch/lru/0/0"]["skips"] += 1
        with self.assertRaisesRegex(ValueError, "async"):
            validate(self.data)

    def test_population(self):
        self.early["scored"] -= 1
        with self.assertRaisesRegex(ValueError, "request"):
            validate(self.data)
