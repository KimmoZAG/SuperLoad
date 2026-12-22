import json
import os
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from superload.benchmark.compact import compact, retain
from superload.integrations.dynamic import DynamicConfig, DynamicIndex, DynamicShard, Entry
from superload.integrations.hybrid import PAGE


class EvictionTest(unittest.TestCase):
    def test_fifo_keeps_only_an_intact_suffix(self):
        a = Entry("a", 128, 0)
        b = Entry("b", 4096, a.blocks)
        self.assertEqual(retain([a, b], a.blocks), [])
        self.assertEqual(retain([a, b], b.blocks), [b])
        self.assertEqual(retain([a, b], a.blocks + b.blocks), [a, b])
        with self.assertRaises(ValueError):
            retain([], -1)


@unittest.skipUnless(os.name == "posix", "Linux file locks")
class CompactTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "source"
        self.out = Path(temp.name) / "new"
        self.cfg = self.config(self.root)
        for rank in range(2):
            DynamicShard(self.cfg, rank, {}).close()
        with closing(DynamicIndex(self.cfg)) as index:
            a = index.reserve([1] * 129, 128)
            b = index.reserve([2] * 257, 256)
            index.publish((0, 1), (a, b))
        self.keep = b.blocks
        for rank in range(2):
            with closing(DynamicShard(self.cfg, rank, {})) as shard:
                with shard.file.open("r+b") as file:
                    file.seek(b.first_page * PAGE)
                    file.write(bytes([rank + 4]))

    def config(self, source):
        return DynamicConfig(
            dict(path=source, dynamic_store_mib=128, snapshot_stride=128), "fixture"
        )

    def test_copy_reopen_and_append(self):
        plan = compact(self.root, self.keep)
        self.assertEqual((plan["evicted"], plan["retained"]), (1, 1))
        self.assertFalse(self.out.exists())
        manifest = self.cfg.manifest.read_bytes()
        report = compact(self.root, self.keep, self.out)
        self.assertEqual(self.cfg.manifest.read_bytes(), manifest)
        self.assertEqual(report["after_mib_per_rank"], self.keep)
        with closing(DynamicIndex(self.config(self.out))) as index:
            self.assertIsNone(index.match([1] * 129))
            self.assertEqual(index.match([2] * 257)[1], 256)
            self.assertEqual(index.reserve([3] * 129, 128).first_page, self.keep)
        for rank in range(2):
            with closing(DynamicShard(self.config(self.out), rank, {})) as shard:
                with shard.file.open("rb") as file:
                    self.assertEqual(file.read(1), bytes([rank + 4]))

    def test_locks_and_existing_paths(self):
        for owner in (lambda: DynamicIndex(self.cfg), lambda: DynamicShard(self.cfg, 1, {})):
            with closing(owner()), self.assertRaisesRegex(RuntimeError, "already in use"):
                compact(self.root, self.keep, self.out)
        for path in (self.root, self.root / "nested", self.root.parent):
            with self.assertRaises(ValueError):
                compact(self.root, self.keep, path)

    def test_no_destination_after_verification_failure(self):
        with patch.object(DynamicShard, "write", return_value=None):
            with self.assertRaisesRegex(ValueError, "readback"):
                compact(self.root, self.keep, self.out)
        self.assertFalse(self.out.exists())

    def test_bad_layout_and_missing_rank(self):
        path = self.root / "dynamic-rank1.json"
        raw = json.loads(path.read_bytes())
        raw["layout"] = {"bad": True}
        path.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError, "different TP2"):
            compact(self.root, self.keep)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            compact(self.root, self.keep)
