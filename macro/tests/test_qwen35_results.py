import copy
import unittest

from macro.qwen35_results import ARMS, p95, summarize


def fixture():
    """Synthetic audit input only, with a deliberately slow warmup."""
    data = {}
    for name in ARMS:
        run = data[name] = {"rounds": [], "workers": [[], []]}
        for i in range(7):
            requests = []
            elapsed = 100 if i == 0 else 4 if name == "sl2" else 2
            run["rounds"].append(dict(round=i, warmup=i == 0, elapsed_s=elapsed, requests=requests))
            for j, blocks in enumerate([3, 3, 1, 1]):
                key = f"req{i}{j}"
                job = dict(record=key, sha256=key, blocks=blocks, request_id=key, output_count=16,
                           output_sha256=key, first_sha256=key, prompt_tokens=2048*blocks+64,
                           ttft_ms=10000 if i == 0 else 100, latency_ms=elapsed*1000)
                if name == "verify":
                    requests.append(dict(reference=dict(job, request_id="ref-"+key), restored=job))
                else:
                    requests.append(job)
                if name in ("base", "warm"):
                    continue
                size = (20*blocks+31) << 20
                for rank in (0, 1):
                    run["workers"][rank].append(dict(
                        rank=rank, request_id=key+"-0", bytes=size,
                        payload_bytes=size-304*1024, ready_ms=rank+1, verified=name == "verify"))
    return data


class TestResults(unittest.TestCase):
    def test_pool_elapsed_time_and_remove_warmup(self):
        result = summarize(fixture())
        self.assertAlmostEqual(result["sl_pooled"]["output_tps"], 768/36)
        self.assertEqual(result["sl"]["all"]["ttft_p95_ms"], 100)
        self.assertEqual(result["sl"]["all"]["max_rank_ready_p95_ms"], 2)
        self.assertEqual(result["verify"]["verified_shards"], 56)
        self.assertEqual(p95(range(1, 21)), 19)

    def test_disagreement_is_counted_not_discarded(self):
        data = fixture()
        data["sl"]["rounds"][2]["requests"][2]["output_sha256"] = "changed"
        summary = summarize(data)
        self.assertEqual(summary["sl_pooled"]["agreement"]["output_sha256"], 47)
        self.assertEqual(summary["sl_pooled"]["requests"], 48)

    def test_reject_bad_worker_evidence_or_mixed_workloads(self):
        initial = fixture()
        for target in ("missing", "mismatch", "readback", "bytes", "rank", "repeat"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                data = copy.deepcopy(initial)
                if target == "missing":
                    data["fifo2"]["workers"][1].pop()
                if target == "mismatch":
                    data["sl"]["rounds"][1]["requests"][0]["sha256"] = "other"
                if target == "readback":
                    data["verify"]["workers"][0][0]["verified"] = False
                if target == "bytes":
                    data["sl"]["workers"][1][1]["bytes"] -= 1
                if target == "rank":
                    data["buffered"]["workers"][1][0]["rank"] = 0
                if target == "repeat":
                    del data["sl2"]
                summarize(data)
