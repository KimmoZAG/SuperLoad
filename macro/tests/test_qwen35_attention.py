import hashlib
import json
import unittest
from pathlib import Path

from macro.qwen35_attention_replay import waves
from macro.qwen35_attention_results import DECODE, LAYERS, PREFILL, audit, compare


def captures():
    return [[{f"{layer}.{stage}": "a" * 64 for layer in LAYERS for stage in stages}
             for _ in range(2)] for stages in (PREFILL, PREFILL, DECODE, DECODE)]


def fixture():
    rows, steps, ranks = [], [], [[], []]
    for wave, k in waves():
        jobs = []
        for record, n in [(k, 6208 if k == 4918 else 2112), (132, 70)]:
            top = [[str(i) * 64, -float(i)] for i in range(5)]
            jobs.append(dict(record=record, prompt_tokens=n, top=[top] * 16, output_count=16,
                             request_id=f"{wave}-{record}", sha256=str(record), output_sha256="result",
                             first_sha256="0" * 64))
        rows.append(dict(wave=wave, policy="single", requests=jobs))
        ids = [j["request_id"] + "-0-x" for j in jobs]
        p = jobs[0]["prompt_tokens"]
        samples = captures()
        for s in range(18):
            spans = []
            if s < 2:
                spans.append([ids[0], 0, p - 64] if not s else [ids[0], p - 64, 64])
            elif s < 17:
                spans.append([ids[0], p + s - 2, 1])
            if s >= 2:
                spans.append([ids[1], 0, 70] if s == 2 else [ids[1], 70 + s - 3, 1])
            steps.append(dict(step=len(steps), spans=spans, policy="single"))
            if s < 4:
                for r in (0, 1):
                    ranks[r].append(dict(wave=wave, step=s + 1, rank=r, stages=samples[s][r],
                                         requests=[v[0] for v in spans], rows=sum(v[2] for v in spans)))
    return rows, steps, ranks


class TestAttention(unittest.TestCase):
    def test_steps_and_shards_are_separate(self):
        a, b = captures(), captures()
        b[0][0]["11.key"] = "b" * 64
        for r in (0, 1):
            b[3][r]["7.attention"] = "d" * 64
        b[3][0]["3.attention"] = "c" * 64
        changes = compare(a, b)
        self.assertEqual(changes["prefill"], {"key": [11, [0]]})
        self.assertEqual(changes["token3"], {"attention": [3, [0]]})
        self.assertFalse(changes["tail"] or changes["token2"])

    def test_matched_steps(self):
        rows, steps, ranks = fixture()
        diff = audit(rows, steps, ranks)
        self.assertEqual(len(diff["4918"]), 6)
        ranks[1][-1]["requests"].reverse()
        with self.assertRaisesRegex(ValueError, "wrong forward"):
            audit(rows, steps, ranks)

    def test_no_missing_attention_or_extra_rank_records(self):
        rows, steps, ranks = fixture()
        ranks[0].append(ranks[0][-1])
        with self.assertRaisesRegex(ValueError, "extra"):
            audit(rows, steps, ranks)
        del ranks[0][1]["stages"]["3.key"]
        with self.assertRaisesRegex(ValueError, "capture"):
            audit(rows, steps, ranks)

    def test_no_comparison_after_token_divergence(self):
        rows, steps, ranks = fixture()
        job = rows[0]["requests"][0]
        job["top"][1] = [["e" * 64, 0]] + job["top"][1][1:]
        job["output_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "history"):
            audit(rows, steps, ranks)

    def test_published_digest(self):
        root = Path(__file__).resolve().parents[1] / "diagnostics" / "qwen35-attention-20261222"
        raw = (root / "comparisons.json").read_bytes().replace(b"\r\n", b"\n")
        meta = json.loads((root / "identity.json").read_bytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(), meta["files_sha256"]["comparisons.json"])
        rows = [r for values in json.loads(raw).values() for r in values]
        self.assertEqual(len(rows), 18)
        self.assertTrue(all(not r["first"][stage] for r in rows
                            for stage in ("prefill", "tail", "token2")))
        changed = [r["first"]["token3"] for r in rows if r["first"]["token3"]]
        self.assertEqual(len(changed), 17)
        for stages in changed:
            first = stages["attention"][0]
            for field in ("query", "key", "value", "input"):
                self.assertGreater(stages[field][0], first)
            self.assertEqual(stages["mlp"], [first, [0, 1]])
