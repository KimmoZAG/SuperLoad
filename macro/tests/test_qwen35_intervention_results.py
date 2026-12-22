import gzip
import json
import unittest
from pathlib import Path

from macro.qwen35_intervention_results import audit, expected_waves

ROOT = Path(__file__).resolve().parents[1] / "diagnostics" / "qwen35-decode-20261220"


def fixture():
    # Reuse real scores from the untreated path control for every arm. The
    # operator events here are test doubles, not new device measurements.
    old = json.loads(gzip.decompress((ROOT / "path.json.gz").read_bytes()))
    samples = {(r["rep"], r["phase"]): r["requests"] for r in old["rows"]}
    rows, steps, workers = [], [], [[], []]
    metric = dict(count=64, changed=0, reference="a"*64, actual="a"*64,
                  norm_sq=3, sse=0, max_abs=0)
    for i, (wave, rep, _, peer, mode) in enumerate(expected_waves(False)):
        phase = {0: "alone", 132: "short_a", 140: "medium"}[peer]
        group = [dict(j, request_id=f"cmpl-{i}-{k}") for k, j in enumerate(samples[rep, phase])]
        rows.append(dict(wave=wave, rep=rep, mode=mode, policy="single", requests=group))
        ids = [j["request_id"] + "-0-abcd" for j in group]
        for t in range(15 + len(group)):
            spans = []
            for k, j in enumerate(group):
                if k <= t < k+16:
                    offset = t-k
                    start = j["prompt_tokens"] + offset - 1 if offset else 0
                    spans.append([ids[k], start, 1 if offset else j["prompt_tokens"]])
            steps.append(dict(step=len(steps), spans=spans, policy="single"))
        if peer:
            for rank in range(2):
                for stage in ("qkvz", "expert"):
                    workers[rank].append(dict(wave=wave, rank=rank, requests=ids, mode=mode, stage=stage,
                                              decodes=1, rows=group[-1]["prompt_tokens"] + 1,
                                              difference=metric if mode in (stage, "both") else None))
    return rows, steps, workers


class TestInterventionAudit(unittest.TestCase):
    def test_control_scores_without_recovery(self):
        items = audit(*fixture(), include_text=False)
        self.assertEqual(len(items), 16)
        self.assertTrue(all(v["split"] == v["control_split"] for v in items))
        self.assertEqual({v["split"] for v in items}, {6, 9})
        self.assertTrue(all(not v["first_decode_scores_changed"] for v in items))

    def test_unexpected_mask(self):
        rows, steps, events = fixture()
        events[0][0]["difference"] = {}
        with self.assertRaisesRegex(ValueError, "mask"):
            audit(rows, steps, events, include_text=False)

    def test_wrong_tp_shape(self):
        rows, steps, events = fixture()
        events[1][1]["rows"] += 1
        with self.assertRaisesRegex(ValueError, "operator and scheduler"):
            audit(rows, steps, events, include_text=False)

    def test_no_silent_text_subset(self):
        with self.assertRaises(ValueError):
            audit(*fixture(), include_text=True)
