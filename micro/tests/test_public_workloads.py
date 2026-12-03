import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from micro.workloads.audit_public_workloads import read_completions
from micro.workloads.rebuild_public_workloads import rebuild_trace


class PublicWorkloadsTest(unittest.TestCase):
    def test_followup_completion_does_not_count_unfinished_preflight(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "run-buffered.log"
            first.write_text("2026-11-28T18:12:19+00:00 mooncake-conversation process and NPU check\n"
                             "| 5 910B2 | OK |\n", encoding="utf-8")
            resume = root / "resume.log"
            resume.write_text("2026-11-28T18:16:37+00:00 mooncake-conversation process and NPU check\n"
                              "| 5 910B2 | OK |\n"
                              "buffered: completed trial 1/2, 192 controls\n"
                              "buffered: completed trial 2/2, 192 controls\n"
                              "2026-11-28T18:22:17+00:00 mooncake-conversation measurement recorded\n",
                              encoding="utf-8")
            completed, unfinished = read_completions([first, resume])
            result, = completed.values()
            self.assertEqual(result["log"], resume.name)
            self.assertEqual(result["rounds"], [(1, 192), (2, 192)])
            self.assertEqual([entry["log"] for entry in unfinished], [first.name])

    def test_checks_download_bytes_before_rebuilding_plan(self):
        payload = b'{"hash_ids": [], "timestamp": 0}\n'
        source = {
            "trace_file": "mooncake-conversation.jsonl",
            "url": "https://example.test/trace.jsonl",
            "sha256": sha256(payload).hexdigest(),
        }

        def download(command, *, check):
            # Changed whitespace keeps the rows equivalent but changes the pinned bytes.
            self.assertTrue(check)
            Path(command[command.index("--output") + 1]).write_bytes(payload.rstrip(b"\n") + b" \n")

        with (TemporaryDirectory() as temporary,
              patch("micro.workloads.rebuild_public_workloads.subprocess.run", side_effect=download),
              patch("micro.workloads.rebuild_public_workloads.build_plan") as build):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                rebuild_trace("mooncake-conversation", source, Path(temporary))
            build.assert_not_called()
