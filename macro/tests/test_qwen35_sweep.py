import unittest

from macro.qwen35_sweep import MIB, audit_job, coverage, index_workers, offsets
from macro.qwen35_replay import replay_plan
from macro.qwen35_margins import digest, top_two


class TestSweep(unittest.TestCase):
    def test_greedy_tie_keeps_chosen_token_and_rejects_wrong_winner(self):
        scores = {"token_id:7": -1, "token_id:9": -1, "token_id:4": -2}
        result = top_two(dict(token_ids=[9], logprobs=dict(top_logprobs=[scores])))
        self.assertEqual(result["first_sha256"], digest(9))
        self.assertEqual(result["second_sha256"], digest(7))
        self.assertEqual(result["gap"], 0)
        with self.assertRaises(ValueError):
            top_two(dict(token_ids=[4], logprobs=dict(top_logprobs=[scores])))

    def test_static_seed_bound_uses_only_full_hybrid_blocks(self):
        result = coverage()
        self.assertEqual(result["requests"], 543)
        self.assertEqual(result["shared_128"], 293)
        self.assertEqual(result["by_blocks"], {"0": 537, "1": 2, "2": 1, "3": 3})
        self.assertEqual(result["max_shared_tokens"], 13*2048)

    def test_timing_plan_keeps_warmup_separate(self):
        plan = [list(range(start, start+4)) for start in range(0, 28, 4)]
        self.assertEqual(replay_plan(plan, True, None), [plan[0]] + [
            list(range(start, start+8)) for start in (4, 12, 20)])
        times = offsets()
        self.assertEqual(times[:3], [0, 176, 1387])
        self.assertEqual(replay_plan(plan, False, times), [plan[0], list(range(4, 28))])
        for bad in ([], times[1:], times[::-1], times[:-1]+[float("inf")]):
            with self.assertRaises(ValueError):
                replay_plan(plan, False, bad)
        with self.assertRaises(ValueError):
            replay_plan(plan[:-1], True, None)

    @staticmethod
    def events():
        return [[dict(request_id="rq-0-abc", rank=rank, bytes=51*MIB,
                      payload_bytes=51*MIB-304*1024, cached_pages=51, storage_bytes=0,
                      verified=False, ready_ms=3, release_ms=4, release_group_size=1)]
                for rank in (0, 1)]

    def test_consume_once_and_check_both_workers(self):
        job = dict(request_id="rq", blocks=1)
        workers = index_workers(self.events())
        audit_job(job, "hot", "h4", workers)
        with self.assertRaisesRegex(ValueError, "missing reload"):
            audit_job(job, "hot", "h4", workers)
        with self.assertRaisesRegex(ValueError, "cache accounting"):
            audit_job(job, "hot", "c4", index_workers(self.events()))
        for change in (dict(storage_bytes=MIB), dict(release_ms=2), dict(cached_pages=50),
                       dict(payload_bytes=0), dict(verified=True)):
            events = self.events()
            events[1][0].update(change)
            with self.assertRaises(ValueError):
                audit_job(job, "hot", "r4", index_workers(events))
        events = self.events()
        events[0] *= 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            index_workers(events)
