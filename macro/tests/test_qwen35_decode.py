import unittest

from macro.qwen35_decode_replay import plan, scores
from macro.qwen35_decode_results import compare, counts, schedule, validate_scores
from macro.qwen35_gdn_results import CASES, LAYERS, ROWS, check_metric, operator_results
from macro.qwen35_margins import digest


def job(rid, picked):
    top = [scores(t, {f"token_id:{j}": -j / 8 if j >= 2 else -0.1 for j in range(5)})
           for t in picked]
    return dict(request_id=rid, output_count=16, prompt_tokens=112, record=153, sha256="prompt",
                first_sha256=digest(picked[0]), output_sha256=str(picked), top=top)


class TestDecode(unittest.TestCase):
    def setUp(self):
        self.left = job("cmpl-alpha", [0]*16)
        self.right = job("cmpl-beta", [0]*15+[1])
        self.rows = [dict(policy="single", requests=[j]) for j in (self.left, self.right)]
        self.steps = []
        for req in (self.left, self.right):
            for offset, count in [(0, 64), (64, 48)] + [(112+i, 1) for i in range(15)]:
                self.steps.append(dict(step=len(self.steps), policy="single",
                                       spans=[[req["request_id"]+"-0-ffff", offset, count]]))

    def test_last_token_and_tied_pick(self):
        validate_scores(self.right)
        self.assertEqual(self.right["top"][-1][0][0], digest(1))
        traces = schedule(self.rows, self.steps, {})
        item = compare(self.left, self.right, traces)
        self.assertEqual(item["token"], 16)
        self.assertEqual(item["left"]["step"], 16)
        self.assertEqual(item["right"]["step"], 33)
        self.assertTrue(item["same_history"])
        self.assertEqual(counts([None, item])["tied"], 1)
        self.assertEqual(counts([item])["swapped_top_two"], 1)

    def test_first_output_comes_from_last_prefill(self):
        traces = schedule(self.rows, self.steps, {})
        item = compare(self.left, job("cmpl-beta", [1]*16), traces)
        self.assertEqual(item["token"], 1)
        self.assertEqual(item["left"]["step"], 1)
        self.assertEqual(item["left"]["prefills"], 1)

    def test_invalid_scores_and_inconsistent_digest(self):
        with self.assertRaisesRegex(ValueError, "non-greedy"):
            scores(3, {str(t): -t for t in range(5)})
        with self.assertRaisesRegex(ValueError, "candidate scores"):
            scores(0, {"0": float("nan")})
        self.right["output_sha256"] = self.left["output_sha256"]
        with self.assertRaisesRegex(ValueError, "digest disagreement"):
            compare(self.left, self.right, {})

    def test_coverage_from_confirmed_external_offset(self):
        hits = {"cmpl-alpha": dict(tokens=64, request_id="cmpl-alpha-0-ffff")}
        with self.assertRaisesRegex(ValueError, "coverage"):
            schedule(self.rows, self.steps, hits)
        item = compare(self.left, self.right, schedule(self.rows, self.steps[1:], hits))
        self.assertFalse(item["same_history"])
        self.assertTrue(item["same_step_spans"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            schedule(self.rows, self.steps[1:-1], hits)

    def test_reverse_pass(self):
        waves = list(plan([dict(record=i) for i in range(129, 193)]))
        self.assertEqual(sum(len(w[-1]) for w in waves), 538)
        groups = [[(phase, policy, i) for phase, r, policy, i, _ in waves
                   if phase in ("control", "reload") and r == rep] for rep in (0, 1)]
        self.assertEqual(groups[0], groups[1][::-1])


class TestProbe(unittest.TestCase):
    def test_rank_and_width_coverage(self):
        metric = dict(count=128, dtype="torch.float32", reference="f"*64, actual="f"*64,
                      changed=0, sse=0, max_abs=0, norm_sq=9)
        ranks = [[], []]
        for rank in (0, 1):
            for layer in LAYERS:
                for record in (153, 150):
                    for stage in ("in_proj_ba", "in_proj_qkvz", "prefill", "decode"):
                        kernel = stage in ("prefill", "decode")
                        for width, pos in (CASES if kernel else ROWS):
                            event = dict(stage=stage, record=record, layer=layer, width=width,
                                         position=pos, rank=rank, output=metric)
                            if kernel:
                                tokens = 1 if stage == "decode" else {153:112, 150:782}[record]
                                event.update(state=metric, tokens=tokens)
                            ranks[rank].append(event)
        stats = operator_results(ranks)
        self.assertEqual(stats["decode.state"]["small"]["exact"], 72)
        self.assertEqual(stats["in_proj_ba.output"]["large"]["exact"], 48)
        ranks[1].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            operator_results(ranks)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            check_metric(dict(metric, changed=1, sse=1, max_abs=1))
