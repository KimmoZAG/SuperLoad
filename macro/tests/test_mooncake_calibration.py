import unittest

from macro.mooncake_calibration import build_candidates, reload_cohorts, score_candidate, select_candidate


class CandidateSelectionTests(unittest.TestCase):
    def test_each_candidate_is_scored_on_its_own_reload_cohorts(self):
        deadlines = {"low": 10, "high": 100}
        first = [
            {"case_id": "a", "reloaded_blocks": 4, "storage_bytes": 0, "kv_ready_ms": 4},
            {"case_id": "b", "reloaded_blocks": 16, "storage_bytes": 16 << 20, "kv_ready_ms": 90},
            {"case_id": "c", "reloaded_blocks": 0, "storage_bytes": 0, "kv_ready_ms": None},
        ]
        second = [
            {"case_id": "a", "reloaded_blocks": 0, "storage_bytes": 0, "kv_ready_ms": None},
            {"case_id": "b", "reloaded_blocks": 16, "storage_bytes": 16 << 20, "kv_ready_ms": 95},
            {"case_id": "c", "reloaded_blocks": 1, "storage_bytes": 4 << 20, "kv_ready_ms": 3},
        ]
        scored = [score_candidate("candidate-01", {}, first, deadlines),
                  score_candidate("candidate-02", {}, second, deadlines)]
        self.assertEqual(scored[0]["cohorts"]["low"], ["a"])
        self.assertEqual(scored[1]["cohorts"]["low"], ["c"])
        self.assertEqual(select_candidate(scored)["tag"], "candidate-02")

        second[1]["kv_ready_ms"] = 101
        scored[1] = score_candidate("candidate-02", {}, second, deadlines)
        self.assertEqual(select_candidate(scored)["tag"], "candidate-01")

        second[1]["kv_ready_ms"] = 95
        second[2]["kv_ready_ms"] = 11
        self.assertIsNone(select_candidate([score_candidate("candidate-02", {}, second, deadlines)]))

        second[2]["kv_ready_ms"] = None
        self.assertIsNone(select_candidate([score_candidate("candidate-02", {}, second, deadlines)]))

        second[1]["kv_ready_ms"] = 95
        second[2]["reloaded_blocks"] = 0
        self.assertIsNone(select_candidate([score_candidate("candidate-02", {}, second, deadlines)]))

    def test_reload_ready_without_submitted_pages_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing submitted reload page count"):
            reload_cohorts([{"case_id": "a", "kv_ready_ms": 1}], require_both=False)

    def test_medium_reloads_are_not_scored_as_large_requests(self):
        rows = [{"case_id": str(pages), "reloaded_blocks": pages, "kv_ready_ms": 1}
                for pages in (1, 4, 5, 15, 16, 17)]
        self.assertEqual(reload_cohorts(rows), {"low": ["1", "4"], "high": ["16", "17"]})

    def test_host_cache_reads_count_as_short_arrivals_for_candidate_generation(self):
        def record(request, arrival, issued, pages, *, low, storage_bytes):
            return {"replay": "baseline", "request_id": request, "arrival_ns": arrival, "issued_ns": issued,
                    "pages": pages, "remaining_pages": 32, "low": low,
                    "storage_bytes": storage_bytes, "read_ns": pages}

        grid = build_candidates([
            record("low-1", 10, 20, 4, low=True, storage_bytes=0),
            record("low-2", 30, 40, 4, low=True, storage_bytes=0),
            record("high", 50, 60, 2, low=False, storage_bytes=2),
            record("high", 50, 70, 16, low=False, storage_bytes=16),
        ], read_workers=256)
        self.assertEqual(grid["short_reload_pages"], 4)
        self.assertEqual(grid["large_reload_min_pages"], 16)
        self.assertEqual(grid["low_read_requests"], 2)
        self.assertEqual(grid["samples_by_pages"], {2: 1, 16: 1})
        self.assertEqual(grid["read_workers"], 256)
        self.assertTrue(grid["candidates"])
        self.assertTrue(all(candidate["read_workers"] == 256 for candidate in grid["candidates"]))
