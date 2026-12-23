import unittest

from superload.integrations.dynamic import DynamicConfig, Hotspot, RecentPrefixes, WriteProfile


class RecentDemandTest(unittest.TestCase):
    def setUp(self):
        self.hot = Hotspot(max_gap=2, min_visits=4, multiplier=4)

    def test_separate_lifetime_count_and_recent_score(self):
        history = RecentPrefixes(128, hotspot=self.hot)
        for i in range(6):
            previous, score = history.observe_request([1] * 4200)
            self.assertEqual((previous, score), (i, i if i < 3 else 4*i))
            history.observe_count([2] * 4200)
        history.observe_count([3])  # Also ages the streak without making any prefix.
        self.assertEqual(history.observe_request([1] * 4200), (6, 0))
        self.assertEqual(history.observe_request([1] * 4200), (7, 1))

    def test_bound_eviction_and_shorter_match(self):
        h = RecentPrefixes(2048, limit=3, hotspot=self.hot)
        h.observe_count([1] * 6208)
        self.assertEqual(h.observe_request([1] * 4097), (1, 1))
        h.observe_count([3] * 6208)
        self.assertEqual(h.observe_request([1] * 4097), (0, 0))
        self.assertEqual(set(h.keys), set(h.recent))
        self.assertEqual(len(h.recent), 3)

    def test_cold_start_and_profile_caps_are_not_bypassed(self):
        policy = WriteProfile({"4096": dict(gain_ms=66.21, write_ms=892.38, max_hits=16),
                               "6144": dict(gain_ms=33.82, write_ms=1116.32, max_hits=16)})
        h = RecentPrefixes(128, hotspot=self.hot)
        for visit in range(1, 21):
            _, score = h.observe_request([1] * 4200)
            self.assertEqual(policy.admits(4096, score), visit >= 5)
            self.assertFalse(policy.admits(6144, score))
            self.assertFalse(policy.admits(2048, score))

    def test_off_is_the_original_history(self):
        h = RecentPrefixes(128)
        for i in range(20):
            self.assertEqual(h.observe_request([1] * 4200), (i, i))
        self.assertFalse(h.recent)

    def test_strict_opt_in(self):
        valid = dict(max_gap=2, min_visits=4, multiplier=4)
        self.assertEqual(Hotspot.parse(valid), self.hot)
        for bad in (None, {}, valid | dict(multiplier=17), valid | dict(min_visits=2),
                    valid | dict(max_gap=True), valid | dict(max_gap=1.5), valid | dict(extra=1)):
            with self.assertRaises(ValueError):
                Hotspot.parse(bad)
        with self.assertRaisesRegex(ValueError, "write_profile"):
            DynamicConfig(dict(dynamic_store_mib=128, write_hotspot=valid), "test")
