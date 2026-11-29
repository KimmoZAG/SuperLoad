import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.rebuild_public_workloads import rebuild_trace


class PublicWorkloadsTest(unittest.TestCase):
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
              patch("experiments.rebuild_public_workloads.subprocess.run", side_effect=download),
              patch("experiments.rebuild_public_workloads.build_plan") as build):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                rebuild_trace("mooncake-conversation", source, Path(temporary))
            build.assert_not_called()
