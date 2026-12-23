import gzip
import json
import tempfile
import unittest
from pathlib import Path, PurePosixPath, PureWindowsPath

from macro.qwen35_adaptive import ARMS, config, options, schedule, verify_config
from macro.qwen35_adaptive_results import audit, check_decision
from macro.qwen35_pressure import ARMS as SLOTS, CAPACITY
from macro.qwen35_pressure_results import client_id


def fixture():
    # Adapt the archived synchronous arm to one isolated address space.
    # Extra solo rows are synthetic controls for testing score separation only.
    source = Path(__file__).parents[1] / "diagnostics/qwen35-value-20261222/measurements.json.gz"
    data = json.loads(gzip.decompress(source.read_bytes()))
    rows = [r | dict(arm="guarded") for r in data["rows"]
            if r["arm"] == "early" or r["phase"] in ("warmup", "control", "control2")]
    refs = {j["record"]: j for r in rows if r["phase"] == "control" for j in r["requests"]}
    for i, r in enumerate(rows):
        r["wave"] = i
    ids = {j["request_id"] for r in rows for j in r["requests"]}
    for phase, keys in list(schedule())[len(rows):]:
        i = len(rows)
        rows.append(dict(arm="guarded", wave=i, phase=phase, elapsed_s=10,
                         requests=[refs[keys[0]] | dict(request_id=f"test-{i}")]))
    base = SLOTS.index("early") * CAPACITY
    ranks = [[e | dict(snapshot_page=e["snapshot_page"]-base) for e in log if client_id(e) in ids]
             for log in data["ranks"]]
    decisions = [q for q in data["decisions"] if client_id(q) in ids]
    steps = [s for s in data["steps"] if s["arm"] == "early"]
    return rows, ranks, decisions, steps, data["manifests"]["early"]


class AdaptiveTrial(unittest.TestCase):
    def test_read_archive_using_the_producers_path_flavour(self):
        for original in (PurePosixPath("/srv/q35/async"), PureWindowsPath("D:/lab/q35/async")):
            with self.subTest(original=original), tempfile.TemporaryDirectory() as path:
                root = Path(path)
                saved = config(original, "async")
                active = saved["kv_connector_extra_config"]
                (root / "trial.cfg").write_text(json.dumps(saved))
                (root / "trial.active.json").write_text(json.dumps(active))
                verify_config(root, "async")
                with self.assertRaisesRegex(ValueError, "configuration"):
                    verify_config(root, "async", live=True)
                active["path"] = str(original.parent / "other.store")
                (root / "trial.active.json").write_text(json.dumps(active))
                (root / "trial.cfg").write_text(json.dumps(saved))
                with self.assertRaisesRegex(ValueError, "configuration"):
                    verify_config(root, "async")

    def test_local_live_run_and_relative_archive(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for origin in (root, Path("relative")):
                data = config(origin, "guarded")
                (root / "trial.cfg").write_text(json.dumps(data))
                (root / "trial.active.json").write_text(json.dumps(data["kv_connector_extra_config"]))
                if origin == root:
                    verify_config(root, "guarded", live=True)
                else:
                    with self.assertRaisesRegex(ValueError, "absolute"):
                        verify_config(root, "guarded")

    def test_validate_the_active_arm_before_serving_and_after_copy(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            data = config(root / "original", "async")
            (root / "trial.cfg").write_text(json.dumps(data))
            (root / "trial.active.json").write_text(json.dumps(data["kv_connector_extra_config"]))
            verify_config(root, "async")
            with self.assertRaises(ValueError):
                verify_config(root, "async", live=True)
            with self.assertRaises(ValueError):
                verify_config(root, "pipeline")

    def test_isolate_one_change_per_arm(self):
        for a, b, name in zip(ARMS[:-1], ARMS[1:],
                              ("write_hotspot", "async_write_mib", "pipeline_writes", "reload_feedback"),
                              strict=True):
            params = options(b)
            params.pop(name)
            self.assertEqual(options(a), params)

    def test_archived_writes_and_reads(self):
        report = audit("guarded", *fixture())
        self.assertEqual(report["measured"]["requests"], 48)
        self.assertEqual(report["measured"]["reads"], 3)
        self.assertEqual(report["measured"]["writes"], 2)
        self.assertEqual(report["multi_write_batches"], 1)
        self.assertEqual(report["solo"]["requests"], 8)

    def test_partial_rank_index_and_missing_dispatch(self):
        for position in ("tp", "index", "steps"):
            rows, ranks, quotes, steps, index = fixture()
            if position == "tp":
                ranks[1].pop()
            elif position == "index":
                index["entries"].pop()
            else:
                steps.pop()
            with self.assertRaises(ValueError):
                audit("guarded", rows, ranks, quotes, steps, index)

    def test_async_breakdown_and_feedback_bounds(self):
        rows, ranks, quotes, steps, index = fixture()
        for r in rows:
            r["arm"] = "feedback"
        for log in ranks:
            for e in log:
                if e["event"] == "write":
                    e.update(stage_ms=5, queue_ms=1, persist_ms=e["write_ms"]-6)
        audit("feedback", rows, ranks, quotes, steps, index)
        ranks[0][0]["queue_ms"] += 1
        with self.assertRaisesRegex(ValueError, "write timing"):
            audit("feedback", rows, ranks, quotes, steps, index)
        with self.assertRaisesRegex(ValueError, "range"):
            check_decision(quotes[0] | dict(service_ms=5000), options("feedback"), 4096)
