import tempfile
import unittest
from pathlib import Path

from superload.integrations.prefix_store import PrefixExtent, PrefixStore, prefix_key


class PrefixStoreTest(unittest.TestCase):
    def test_longest_complete_prefix_and_byte_extent(self):
        with tempfile.TemporaryDirectory() as root:
            store = PrefixStore(root, model="model", block_size=2, create=True)
            store.page_bytes = 4
            store.layout = [["layer", [2, 1], "uint8", 4]]
            store.append(prefix_key([1, 2], 2), 1, [b"abcd"])
            store.append(prefix_key([1, 2, 3, 4], 4), 2, [b"efgh", b"ijkl"])
            reopened = PrefixStore(root, model="model", block_size=2)
            self.assertEqual(reopened.match([1, 2, 3, 4, 5], computed=2), PrefixExtent(1, 2))
            self.assertEqual(reopened.match([1, 2, 3, 4]), PrefixExtent(0, 1))
            self.assertIsNone(reopened.match([1, 2]))
            self.assertEqual(reopened.file.read_bytes(), b"abcdefghijkl")
            with self.assertRaises(ValueError):
                PrefixStore(root, model="other-model", block_size=2)

    def test_failed_seed_rolls_back_new_bytes(self):
        with tempfile.TemporaryDirectory() as root:
            store = PrefixStore(root, model="model", block_size=2, create=True)
            store.page_bytes = 4
            store.append("valid", 1, [b"abcd"])
            with self.assertRaisesRegex(ValueError, "wrong number"):
                store.append("bad", 1, [b"xyz"])
            reopened = PrefixStore(root, model="model", block_size=2)
            self.assertEqual(reopened.file.read_bytes(), b"abcd")
            self.assertEqual(reopened.entries, {"valid": PrefixExtent(0, 1)})
            self.assertFalse((Path(root) / "manifest.tmp").exists())
