"""Offline regression checks for the release builder."""

import io
import tarfile
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path

from build_release import normalize_sdist, sha, verify_wheel


class TestRelease(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.wheel = self.root / "candidate.whl"
        self.lock = {"version": "0.8.0", "package_sha256": {"superload/plugin.py": sha(b"plugin")}}
        self.metadata = "superload_kv-0.8.0.dist-info/METADATA"
        self.members = {
            "superload/plugin.py": b"plugin",
            self.metadata: b"Name: superload-kv\nVersion: 0.8.0\n",
            **{
                f"superload_kv-0.8.0.dist-info/{name}": b""
                for name in ("WHEEL", "RECORD", "entry_points.txt", "top_level.txt")
            },
        }

    def write_wheel(self):
        with zipfile.ZipFile(self.wheel, "w") as z:
            for name, data in self.members.items():
                z.writestr(name, data)

    def test_exact_payload(self):
        self.write_wheel()
        verify_wheel(self.wheel, self.lock)

    def test_changed_module(self):
        self.members["superload/plugin.py"] = b"changed"
        self.write_wheel()
        with self.assertRaisesRegex(ValueError, "content mismatch"):
            verify_wheel(self.wheel, self.lock)

    def test_wrong_distribution_version(self):
        self.members[self.metadata] = b"Name: superload-kv\nVersion: 0.7.0\n"
        self.write_wheel()
        with self.assertRaisesRegex(ValueError, "identity"):
            verify_wheel(self.wheel, self.lock)

    def test_untracked_or_duplicate_member(self):
        for name in ("outside.py", "superload/plugin.py"):
            with self.subTest(name=name):
                self.write_wheel()
                with zipfile.ZipFile(self.wheel, "a") as z, warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    z.writestr(name, b"extra")
                with self.assertRaisesRegex(ValueError, "members"):
                    verify_wheel(self.wheel, self.lock)

    def test_sdist_normalizes_ownership_time_and_order(self):
        def build(index, names):
            path = self.root / f"{index}.tar.gz"
            with tarfile.open(path, "w:gz") as archive:
                for name in names:
                    obj = tarfile.TarInfo(name)
                    obj.size = len(name)
                    obj.uid = obj.mtime = index
                    obj.uname = f"builder{index}"
                    archive.addfile(obj, io.BytesIO(name.encode()))
            normalize_sdist(path, 1700000000)
            with tarfile.open(path) as archive:
                for member in archive:
                    self.assertEqual(archive.extractfile(member).read(), member.name.encode())
                    self.assertEqual((member.uid, member.uname, member.mtime), (0, "", 1700000000))
            return path.read_bytes()

        names = ["pkg/pyproject.toml", "pkg/README.md"]
        self.assertEqual(build(1, names), build(2, names[::-1]))
