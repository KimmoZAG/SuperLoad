import ctypes
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from superload import CPU, Geometry, ReloadScheduler
from superload.integrations.hybrid import PAGE, HybridIndex, ReleaseWindow, pages_for, select_blocks, split_pages
from superload.integrations.prefix_store import PrefixExtent, prefix_key


class HybridTest(unittest.TestCase):
    def test_release_window_never_slides_or_blocks_later_groups(self):
        with self.assertRaises(ValueError):
            ReleaseWindow(-1)
        window = ReleaseWindow(1)
        first = window.admit(1)
        self.assertEqual(window.admit(900_000), first)
        second = window.admit(first)
        self.assertGreater(second, first)
        entries = [("a", first, True), ("b", first, False), ("c", second, True)]
        self.assertEqual(window.ready(entries, first), {})
        self.assertEqual(window.ready(entries, second), {"c": 1})
        entries[1] = ("b", first, True)
        self.assertEqual(window.ready(entries, first-1), {})
        self.assertEqual(window.ready(entries, first), {"a": 2, "b": 2})
        off = ReleaseWindow(0)
        self.assertEqual(off.ready([("a", off.admit(1), True), ("b", 0, False)], 1), {"a": 1})

    def test_terminal_state_only_and_all_attention_blocks(self):
        ids = [[0, 0, 9, 10], [1, 3, 5, 6], [0, 0, 7, 8]]
        self.assertEqual(select_blocks(ids, (True, False, True), 3, 11), ((9,), (1, 3, 5), (7,)))

    def test_invalid_destination_fails_closed(self):
        for ids in ([[0], [1]], [[2], [0]], [[1], [1]], [[2], [4]], [[1], []], [[3]]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                select_blocks(ids, (False, True), 1, 4)

    @staticmethod
    def shard():
        return SimpleNamespace(
            page_bytes=PAGE, block_size=2,
            layout=dict(attention_bytes=20*PAGE, state_bytes=30*(PAGE+24576)),
            entries={prefix_key([1, 2], 2): PrefixExtent(0, 51),
                     prefix_key([1, 2, 3, 4], 4): PrefixExtent(51, 71)})

    def test_logical_tokens_are_independent_of_io_pages(self):
        index = HybridIndex([self.shard(), self.shard()])
        self.assertEqual(index.match([1, 2, 3, 4, 5])[1], 4)
        self.assertEqual(index.match([1, 2, 3, 4])[1], 2)
        self.assertIsNone(index.match([1, 2]))
        self.assertIsNone(index.match([2, 1, 3]))
        self.assertEqual(pages_for(PAGE), 1)
        self.assertEqual(pages_for(PAGE+1), 2)

    def test_disagreeing_ranks_and_invalid_extents(self):
        with self.assertRaisesRegex(ValueError, "two TP shards"):
            HybridIndex([self.shard()])
        for bad in (dict(entries={}), dict(block_size=3), dict(page_bytes=4096), dict(layout={})):
            other = self.shard()
            vars(other).update(bad)
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                HybridIndex([self.shard(), other])
        shard = self.shard()
        shard.entries = {"bad": PrefixExtent(0, 50)}
        with self.assertRaisesRegex(ValueError, "length"):
            HybridIndex([shard, shard])

    def test_cross_page_scatter_and_padding(self):
        data = b"a" * PAGE + b"b" * PAGE
        sizes = [24576, PAGE, 24576, PAGE-49152]
        buffers = [ctypes.create_string_buffer(n) for n in sizes]
        spans = [(ctypes.addressof(buf), len(buf)) for buf in buffers]
        geometry = Geometry(layers=1, heads=1, head_dim=1, tokens=PAGE//2, dtype_bytes=1)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "kv.bin"
            path.write_bytes(data)
            with ReloadScheduler(path, geometry=geometry, device=CPU(), chunk_pages=1) as scheduler:
                result = scheduler.submit_scattered([0, 1], split_pages(spans)).result(timeout=10)
                self.assertEqual(result.bytes_copied, len(data))
        self.assertEqual(b"".join(buf.raw for buf in buffers), data)
        with self.assertRaisesRegex(ValueError, "padding"):
            list(split_pages(spans[:-1]))
