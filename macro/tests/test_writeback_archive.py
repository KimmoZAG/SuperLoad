import copy
import gzip
import hashlib
import json
import unittest
from pathlib import Path

from macro.qwen35_cost_results import client_id
from macro.qwen35_snapshot_diff import summarize
from macro.qwen35_write_digests import compare
from macro.qwen35_write_results import summary


ROOT = Path(__file__).resolve().parents[1] / "diagnostics/qwen35-writeback-20261218"


class WritebackArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = (ROOT / "measurements.json.gz").read_bytes()
        identity = json.loads((ROOT / "identity.json").read_bytes())
        if hashlib.sha256(raw).hexdigest() != identity["archive_sha256"]:
            raise ValueError("bad observation archive")
        cls.data = json.loads(gzip.decompress(raw))

    def test_published_summary(self):
        result = summary(self.data)
        self.assertEqual(result, json.loads((ROOT / "summary.json").read_bytes()))
        for name in ("base", "sync", "async"):
            self.assertEqual(result[name]["phases"]["lifecycle"]["n"], 192)
        self.assertEqual(result["async"]["entries"], result["sync"]["entries"])
        self.assertEqual(result["async"]["mib_per_rank"], result["sync"]["mib_per_rank"])
        self.assertEqual(result["async"]["phases"]["cold"]["writes"], 7)
        self.assertEqual(result["async"]["phases"]["repeat"]["writes"], 1)
        self.assertEqual(result["async"]["phases"]["repeat"]["reads"], 14)
        for name in ("serial", "verify"):
            self.assertGreater(result[name]["phases"]["verify"]["reads"], 0)

    def test_snapshot_digests(self):
        raw = (ROOT / "snapshot-digests.json").read_bytes()
        identity = json.loads((ROOT / "identity.json").read_bytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(), identity["snapshot_digests_sha256"])
        records = json.loads(raw)
        manifest = self.data["runs"]["async"]["manifest"]
        self.assertEqual(set(records), {entry["key"] for entry in manifest["entries"]})
        for row in records.values():
            self.assertEqual(set(row), {"async", "base", "sync", "stable"})
            for ranks in row.values():
                self.assertEqual([len(streams) for streams in ranks], [2, 2])
                for streams in ranks:
                    for digest in streams:
                        self.assertEqual(len(bytes.fromhex(digest)), 32)
        self.assertEqual(compare(records)["sync"], dict(attention=7, gdn=7, total=8))

    def test_only_differing_prefix_was_saved_in_different_passes(self):
        digests = json.loads((ROOT / "snapshot-digests.json").read_bytes())
        key, = [k for k, v in digests.items() if v["async"] != v["sync"]]
        for mode, phase in (("sync", "cold"), ("async", "repeat"), ("serial", "verify")):
            run = self.data["runs"][mode]
            requests = {j["request_id"]: (r["phase"], j["record"]) for r in run["rows"]
                        for j in r["requests"]}
            for worker in run["workers"]:
                event, = [e for e in worker if e["prefix_sha256"] == key]
                self.assertEqual(requests[client_id(event)], (phase, 150))
                self.assertEqual(event["event"], "read" if mode == "serial" else "write")
                self.assertEqual(event["tokens"], 4096)
        data = json.loads((ROOT / "record-150.json").read_bytes())
        layers = summarize(data, digests[key])
        self.assertTrue(layers[0]["exact"])
        self.assertAlmostEqual(layers[1]["relative_l2"], 0.000377, places=6)
        self.assertAlmostEqual(layers[3]["relative_l2"], 0.013982, places=6)
        for item in data:
            differing = [r["dtype"] for r in item["rows"] if r["layer"] == 1 and r["changed"]]
            self.assertEqual(differing, ["torch.float32"])
        with self.assertRaises(ValueError):
            summarize(data[::-1], digests[key])
        invalid = copy.deepcopy(data)
        invalid[0]["rows"][0]["sse"] = float("nan")
        with self.assertRaises(ValueError):
            summarize(invalid, digests[key])
        data[0]["rows"].pop()
        with self.assertRaises(ValueError):
            summarize(data, digests[key])

    def test_unpaired_rank_or_invalid_staging_time(self):
        for kind in ("drop", "stage"):
            data = copy.deepcopy(self.data)
            events = data["runs"]["async"]["workers"][0]
            if kind == "drop":
                events.pop(0)
            else:
                events[0]["stage_ms"] += 1
            with self.assertRaises(ValueError):
                summary(data)

    def test_rejects_stale_index_and_input_mismatch(self):
        data = copy.deepcopy(self.data)
        data["runs"]["verify"]["manifest"]["entries"].pop()
        with self.assertRaises(ValueError):
            summary(data)
        data = copy.deepcopy(self.data)
        data["plan"][0]["sha256"] = "wrong"
        with self.assertRaises(ValueError):
            summary(data)

    def test_no_unverified_readback_or_calibration_change(self):
        data = copy.deepcopy(self.data)
        data["runs"]["serial"]["workers"][1][0]["verified"] = False
        with self.assertRaises(ValueError):
            summary(data)
        data = copy.deepcopy(self.data)
        data["runs"]["sync"]["config"]["reload_costs"]["read_mib_s"] += 1
        with self.assertRaises(ValueError):
            summary(data)
