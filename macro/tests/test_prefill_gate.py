import unittest

from superload.integrations.prefill import PrefillGate, policy


class PrefillTests(unittest.TestCase):
    def test_options(self):
        self.assertEqual(policy({}, "load"), "shared")
        for mode in ("by_state", "by_source", "single", "intact"):
            self.assertEqual(policy({"prefill_policy": mode}, "dynamic"), mode)
            for kind in ("seed", "load"):
                with self.assertRaises(ValueError):
                    policy({"prefill_policy": mode}, kind)
        for bad in ("unknown", False, 0, None, [], {}):
            with self.assertRaises(ValueError):
                policy({"prefill_policy": bad}, "dynamic")

    def test_initial_state_distinguishes_zero_from_positive_offset(self):
        for first, other in ((0, 4096), (4096, 0)):
            gate = PrefillGate("by_state")
            self.assertTrue(gate.admit(first, 4878, 128))
            self.assertFalse(gate.admit(other, 4878, 128))
            self.assertTrue(gate.admit(first, 4878, 128))
            self.assertTrue(gate.admit(4878, 4878, 1))
            self.assertFalse(gate.admit(other, 4878, 128))

    def test_intact_avoids_an_extra_partial_prefix_or_suffix(self):
        gate = PrefillGate("intact")
        self.assertTrue(gate.admit(0, 4878, 2048))
        self.assertFalse(gate.admit(0, 4878, 2048))
        self.assertTrue(gate.admit(0, 4878, 4096))
        self.assertTrue(gate.admit(2048, 4878, 2048))
        self.assertFalse(gate.admit(4096, 4878, 781))
        self.assertTrue(gate.admit(4096, 4878, 782))
        self.assertFalse(gate.admit(0, 2048, 128))
        self.assertTrue(gate.admit(0, 2048, 2048))
        self.assertTrue(gate.admit(0, 100, 100))
        self.assertFalse(gate.admit(0, 100, 99))

    def test_single_preserves_decode_and_empty_splits(self):
        gate = PrefillGate("single")
        self.assertTrue(gate.admit(0, 2000, 0))
        self.assertTrue(gate.admit(2049, 2048, 1))
        self.assertTrue(gate.admit(0, 2048, 2048))
        self.assertTrue(gate.admit(100, 100, 1))
        self.assertFalse(gate.admit(0, 2048, 2048))
        self.assertFalse(gate.admit(2048, 2049, 1))

    def test_shared_accepts_every_candidate(self):
        gate = PrefillGate("shared")
        for offset in (0, 128, 4096, 0):
            self.assertTrue(gate.admit(offset, 4878, 1))

    def test_source_separates_reloads_from_local_chunks_in_both_orders(self):
        for restored in (True, False):
            gate = PrefillGate("by_source")
            self.assertTrue(gate.admit(0, 4878, 0, restored=not restored))
            self.assertTrue(gate.admit(4096, 4878, 782, restored=restored))
            self.assertFalse(gate.admit(4096, 4878, 782, restored=not restored))
            self.assertTrue(gate.admit(4878, 4878, 1, restored=not restored))
            self.assertTrue(gate.admit(2048, 4878, 2048, restored=restored))
            self.assertEqual(gate.admit(0, 4878, 4096), not restored)
