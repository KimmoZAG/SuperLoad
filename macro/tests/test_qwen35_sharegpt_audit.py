import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from macro.qwen35_sharegpt_audit import RESULTS, audit, compare_outputs, source_files, verify_build, wheel_files


class TestPairedArchive(unittest.TestCase):
    def test_source_pin_and_archive(self):
        report = verify_build(RESULTS)
        self.assertEqual(report["commit"], "de5c271e5cffd82827c7148e053bb0fd47ffa034")
        self.assertFalse(report["checked_original_wheel"])
        self.assertEqual(audit(RESULTS), json.loads((RESULTS / "audit.json").read_bytes()))

    def test_timed_denominator_and_tails(self):
        report = audit(RESULTS)
        self.assertEqual(report["warmup"]["n"], 4)
        self.assertEqual(report["measured"]["n"], 24)
        self.assertEqual(report["measured"]["first"], 24)
        self.assertEqual(report["measured"]["full"], 18)
        self.assertEqual(report["faster_rounds"], 6)
        for group in report["by_prefix"].values():
            self.assertEqual((group["full"], group["n"]), (9, 12))

    def test_bad_pairing_and_output(self):
        with ZipFile(RESULTS / "matched-replays.zip") as z:
            a, b = [json.loads(z.read(n))["rounds"] for n in ("superload.json", "lmcache.json")]
        b[1]["requests"].reverse()
        with self.assertRaisesRegex(ValueError, "unmatched prompts"):
            compare_outputs(a, b)
        b[1]["requests"].reverse()
        j = b[1]["requests"][0]
        j["output_sha256"] = a[1]["requests"][0]["output_sha256"]
        j["first_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "inconsistent first"):
            compare_outputs(a, b)
        j["first_sha256"] = "invalid"
        with self.assertRaisesRegex(ValueError, "invalid digest"):
            compare_outputs(a, b)

    def test_wheel_and_tree_are_distinct_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wheel = root / "fixture.whl"
            rel = "superload/integrations/hybrid_vllm.py"
            with ZipFile(wheel, "w") as z:
                z.writestr("test.dist-info/METADATA", "Name: superload-kv\nVersion: 0.8.0\n")
                z.writestr(rel, "test")
            expected = dict(plugin_version="0.8.0",
                            plugin_wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest())
            (root / rel).parent.mkdir(parents=True)
            (root / rel).write_bytes(b"test")
            self.assertEqual(wheel_files(wheel, expected), source_files(root))
            (root / rel).write_bytes(b"changed")
            self.assertNotEqual(wheel_files(wheel, expected), source_files(root))
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                wheel_files(wheel, dict(expected, plugin_version="0.7.0"))
            with self.assertRaisesRegex(ValueError, "different wheel"):
                wheel_files(wheel, dict(expected, plugin_wheel_sha256="0" * 64))
