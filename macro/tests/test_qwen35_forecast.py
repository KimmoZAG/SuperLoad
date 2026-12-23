import json
import unittest

from macro.qwen35_forecast import ROOT, forecast, summary


class ForecastTest(unittest.TestCase):
    def test_reproduce_archives(self):
        expected = ROOT / "qwen35-forecast-20261223/summary.json"
        report = summary()
        self.assertEqual(report, json.loads(expected.read_bytes()))
        self.assertEqual(report["first_eligible"]["gap2"], {})
        for key in ("148", "150"):
            self.assertEqual(report["first_eligible"]["gap3"][key]["hot_wave"], 5)
            self.assertEqual(report["first_eligible"]["lifetime"][key]["hot_wave"], 13)

    def test_predict_before_observing_and_exclude_rejected_loads(self):
        samples = [dict(tokens=4096, record=k, rep=2, service_ms=x)
                   for k, x in enumerate((400, 200, 30, 20))]
        profile = {"4096": dict(service_ms=100, saved_ms=125)}
        results = forecast(samples, profile, 0.25, confirm=True)
        self.assertEqual([r["predict_ms"] for r in results["predictions"]], [100, 100, 125, 125])
        self.assertEqual(results["admitted"], 2)
        samples[-1]["rep"] = 1
        with self.assertRaisesRegex(ValueError, "held-out"):
            forecast(samples, profile, 0.25)

    def test_confirm_only_same_direction(self):
        samples = [dict(tokens=4096, record=k, rep=2, service_ms=x)
                   for k, x in enumerate((80, 140, 130, 110, 100, 80))]
        profile = {"4096": dict(service_ms=100, saved_ms=250)}
        results = forecast(samples, profile, 0.5, confirm=True)
        self.assertEqual([r["predict_ms"] for r in results["predictions"]], [100, 100, 100, 115, 115, 100])
