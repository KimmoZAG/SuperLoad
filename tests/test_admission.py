import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from superload.benchmark.admission import ARMS, compare, main
from superload.integrations.dynamic import payload_bytes
from superload.integrations.hybrid import PAGE


def fixture():
    runs = {}
    for arm in ARMS:
        requests = [
            {
                "request_id": str(i),
                "input_sha256": "a" * 64,
                "output_sha256": "b" * 64,
                "arrival_ms": i * 100,
                "finish_ms": i * 100 + 50,
                "ttft_ms": i + 5,
                "phase": "fill" if i < 2 else "steady",
                "output_tokens": 10,
            }
            for i in range(3)
        ]
        events = []
        if arm != "bypass":
            for rank in (0, 1):
                common = {
                    "rank": rank,
                    "tokens": 2048,
                    "bytes": 51 * PAGE,
                    "payload_bytes": payload_bytes(2048),
                }
                events.append(
                    dict(
                        common,
                        request_id="0" if arm == "always" else "1",
                        event="write",
                        write_ms=10 + rank,
                    )
                )
                events.append(dict(common, request_id="2", event="read", ready_ms=20 + rank))
        runs[arm] = {
            "policy": arm,
            "common": {"model": "synthetic", "snapshot_stride": 128, "dynamic_store_mib": 51},
            "requests": requests,
            "events": events,
        }
    return runs


class TestAdmission(unittest.TestCase):
    def test_rank_pairs_are_one_hit_and_two_writes_in_bytes(self):
        runs = fixture()
        runs["second_touch"]["requests"][2]["output_sha256"] = "c" * 64
        report = compare(runs)
        self.assertEqual(report["always"]["fill"]["write_bytes_tp2"], 102 * PAGE)
        self.assertEqual(report["always"]["fill"]["write_ms_p95"], 11)
        self.assertEqual(report["always"]["fill"]["ttft_ms_p95"], 6)
        self.assertEqual(report["always"]["fill"]["output_tokens_per_s"], 20000 / 150)
        self.assertEqual(report["second_touch"]["steady"]["hits"], 1)
        self.assertEqual(report["second_touch"]["steady"]["ready_ms_p95"], 21)
        self.assertEqual(report["second_touch"]["steady"]["mismatches"], ["2"])
        self.assertIsNone(report["bypass"]["steady"]["ready_ms_p95"])

    def test_read_cannot_use_a_later_write_on_either_rank(self):
        for rank in (0, 1):
            with self.subTest(rank=rank):
                runs = fixture()
                for run in runs.values():
                    run["requests"][0].update(phase="steady", arrival_ms=300, finish_ms=350)
                events = runs["always"]["events"]
                events.append(events.pop(2 * rank))
                with self.assertRaisesRegex(ValueError, "earlier write"):
                    compare(runs)

    def test_both_ranks_need_the_same_prior_write(self):
        runs = fixture()
        for run in runs.values():
            run["common"]["dynamic_store_mib"] = 102
            run["requests"][2].update(phase="fill")
            run["requests"].append(dict(run["requests"][2], request_id="3", phase="steady"))
        w0, r0, w1, r1 = runs["always"]["events"]
        runs["always"]["events"] = [
            w0, r0, dict(w0, request_id="1"), dict(w1, request_id="1"), r1, w1
        ]
        with self.assertRaisesRegex(ValueError, "earlier write"):
            compare(runs)

    def test_log_order_is_local_to_each_rank(self):
        runs = fixture()
        for run in runs.values():
            run["requests"][2].update(phase="fill", arrival_ms=0)
            run["requests"].append(dict(run["requests"][2], request_id="3", phase="steady"))
        w0, r0, w1, r1 = runs["always"]["events"]
        runs["always"]["events"] = [w1, r1, w0, r0]
        self.assertEqual(compare(runs)["always"]["fill"]["hits"], 1)

    def test_reject_fill_events_after_steady(self):
        runs = fixture()
        events = runs["always"]["events"]
        events.append(events.pop(0))
        with self.assertRaisesRegex(ValueError, "phase order"):
            compare(runs)

    def test_invalid_pairs(self):
        for mutate in (
            lambda r: r["events"].pop(),
            lambda r: r["events"].append(r["events"][0]),
            lambda r: r["events"][0].update(bytes=1),
            lambda r: r["events"][0].update(rank=True),
            lambda r: r["events"][0].update(request_id="orphan"),
            lambda r: r["events"][0].update(write_ms=float("nan")),
            lambda r: r["events"].__setitem__(slice(None), r["events"][1::2]),
            lambda r: r["requests"][0].update(arrival_ms=1),
            lambda r: r["requests"][0].update(input_sha256="d" * 64),
            lambda r: r["requests"][1].update(request_id="0"),
            lambda r: r["common"].update(model="other"),
        ):
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                runs = fixture()
                mutate(runs["always"])
                compare(runs)

    def test_per_rank_budget_and_bypass(self):
        runs = fixture()
        for run in runs.values():
            run["common"]["dynamic_store_mib"] = 50
        with self.assertRaisesRegex(ValueError, "capacity"):
            compare(runs)
        runs = fixture()
        runs["bypass"]["events"] = runs["always"]["events"]
        with self.assertRaisesRegex(ValueError, "bypass"):
            compare(runs)

    def test_cli_reads_both_ranks_and_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as folder, patch("sys.argv", ["admission", folder]):
            for name, run in fixture().items():
                root = Path(folder, name)
                root.mkdir()
                events = run.pop("events")
                (root / "run.json").write_text(json.dumps(run))
                for rank in (0, 1):
                    path = root / f"stats.rank{rank}.jsonl"
                    path.write_text("".join(json.dumps(e) + "\n" for e in events if e["rank"] == rank))
            out = io.StringIO()
            with redirect_stdout(out):
                main()
            result = json.loads(out.getvalue())
            self.assertEqual(len(result["sha256"]), 9)
            self.assertEqual(result["results"], compare(fixture()))
            path.write_text((root / "stats.rank0.jsonl").read_text())
            with self.assertRaisesRegex(ValueError, "rank differs"):
                main()
