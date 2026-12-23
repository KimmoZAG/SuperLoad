import unittest

from macro.qwen35_dynamic_plan import project
from macro.qwen35_dynamic_results import PAIRED, check_index, paired_deltas, pairs
from superload.integrations.dynamic import payload_bytes
from superload.integrations.hybrid import PAGE


class TestDynamicStudy(unittest.TestCase):
    def test_difference_of_two_pass_means_within_each_record(self):
        phases = {k: [dict(record=1, request_id=k, ttft_ms=t)]
                  for k, t in zip(PAIRED[2:], [500, 200, 300, 600], strict=True)}
        hits = {"load1": 128, "load2": 128}
        self.assertEqual(paired_deltas(phases, hits),
                         {"short": dict(records=1, faster=1, median_delta_ms=-300)})
        hits["load2"] = 256
        with self.assertRaises(ValueError):
            paired_deltas(phases, hits)

    def test_second_touch_defers_the_first_write(self):
        rows = [dict(input_length=127, output_length=8, hash_ids=list(range(8)))] * 129
        rows += [dict(input_length=141, output_length=8, hash_ids=list(range(9)))] * 3
        result = project(rows, 128, dynamic=True, capacity=32, second_touch=True)
        self.assertEqual(result["first_32_hits"], [[131, 128]])
        self.assertEqual(result["first_32_writes"], 1)

    def test_prefix_comparison_uses_the_whole_sequence(self):
        rows = [dict(input_length=129, hash_ids=list(range(9)))] * 129
        rows.extend([dict(input_length=130, hash_ids=[100] + list(range(1, 9))),
                     dict(input_length=130, hash_ids=list(range(8)) + [20])])
        result = project(rows, 128, dynamic=True, capacity=32)
        self.assertEqual(result["first_32_hits"], [[130, 128]])
        self.assertEqual(result["mib_per_rank"], 32)
        self.assertEqual(project(rows, 2048, dynamic=True, capacity=8192)["hits"], 0)

    def test_new_entries_can_only_help_future_requests(self):
        rows = [dict(input_length=127, hash_ids=list(range(8)))] * 129
        rows.extend([dict(input_length=128, hash_ids=list(range(8))),
                     dict(input_length=128, hash_ids=list(range(8))),
                     dict(input_length=130, hash_ids=list(range(9)))])
        self.assertEqual(project(rows, 128, dynamic=False, capacity=32)["hits"], 0)
        self.assertEqual(project(rows, 128, dynamic=True, capacity=32)["first_32_hits"], [[131, 128]])
        self.assertEqual(project(rows, 128, dynamic=True, capacity=31)["hits"], 0)

    def test_rank_pairing_and_verification(self):
        event = dict(event="read", request_id="cmpl-job-0-suffix", tokens=128, rank=0,
                     payload_bytes=payload_bytes(128), bytes=32*PAGE, cached_pages=0,
                     storage_bytes=32*PAGE, ready_ms=5, verified=True, prefix_sha256="test")
        other = event | dict(rank=1)
        self.assertIn(("cmpl-job", "read"), pairs([[event], [other]], True))
        for invalid in [[], [other, other], [other | dict(verified=False)],
                        [other | dict(prefix_sha256="other")], [other | dict(bytes=0)]]:
            with self.assertRaises(ValueError):
                pairs([[event], invalid], True)

    def test_index_must_be_contiguous(self):
        header = dict(stride=128, capacity=8192, schema=1)
        first = dict(tokens=128, first_page=0, key="first")
        second = dict(tokens=128, first_page=32, key="second")
        manifest = dict(header=header, entries=[first, second])
        self.assertEqual(check_index(manifest, 128)[1], 64)
        second["first_page"] -= 1
        with self.assertRaises(ValueError):
            check_index(manifest, 128)
