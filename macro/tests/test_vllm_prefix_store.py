import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

from macro.sharegpt_serving import cache_settings, reset_hbm_prefix_cache
from superload.integrations.prefix_store import PrefixExtent, PrefixStore, page_keys, prefix_key


class PrefixResetTest(unittest.IsolatedAsyncioTestCase):
    async def test_measurement_can_retry_a_busy_hbm_reset_without_resetting_the_connector(self):
        clear = AsyncMock(side_effect=[False, True])
        await reset_hbm_prefix_cache(SimpleNamespace(reset_prefix_cache=clear))
        self.assertEqual(clear.await_args_list, [call(reset_connector=False)] * 2)


class PrefixStoreTest(unittest.TestCase):
    def test_fixed_host_cache_can_select_pages_from_the_warmup_window(self):
        with tempfile.TemporaryDirectory() as root:
            store = PrefixStore(root, model="model", block_size=2, create=True, indexed=True)
            store.page_bytes = 2
            for start in (10, 50):
                tokens = list(range(start, start + 8))
                store.append(prefix_key(tokens, 8), 4, (b"kv",) * 4, keys=page_keys(tokens, 2, 4))
            warm = [{"requests": [{"token_ids": [50, 51, 199]}]}]
            self.assertEqual(cache_settings("fifo", store, 2)["cached_pages"], [2, 6])
            fifo = cache_settings("fifo", store, 2, warmup_sessions=warm)
            self.assertEqual(fifo["cached_pages"], [4, 2])
            self.assertEqual(cache_settings("superload", store, 2, superload_cache="raw", warmup_sessions=warm),
                             fifo)

    def test_indexed_snapshot_restores_a_shorter_prefix_of_a_seed(self):
        with tempfile.TemporaryDirectory() as root:
            store = PrefixStore(root, model="model", block_size=2, create=True)
            store.page_bytes = 2
            tokens = [10, 11, 20, 21, 30, 31, 99]
            store.append(prefix_key(tokens, 6), 3, [b"ab", b"cd", b"ef"], keys=page_keys(tokens, 2, 3))
            indexed = PrefixStore(root, model="model", block_size=2, indexed=True)
            self.assertEqual(indexed.match([10, 11, 20, 21, 88]), PrefixExtent(0, 2))
            self.assertEqual(indexed.match([10, 11, 20, 21, 88], computed=2), PrefixExtent(0, 2))
            self.assertEqual(indexed.match([10, 11, 20, 21, 88, 89, 99], computed=2), PrefixExtent(0, 2))
            self.assertEqual(indexed.match([10, 11, 99, 99, 88]), PrefixExtent(0, 1))
            self.assertIsNone(indexed.match([10, 11, 20, 21, 88], computed=4))

    def test_longest_complete_prefix_and_byte_extent(self):
        with tempfile.TemporaryDirectory() as root:
            store = PrefixStore(root, model="model", block_size=2, create=True)
            store.page_bytes = 4
            store.layout = [["layer", [2, 1], "uint8", 4]]
            keys = page_keys([1, 2, 3, 4], 2, 2)
            store.append(prefix_key([1, 2], 2), 1, [b"abcd"], keys=keys[:1])
            store.append(prefix_key([1, 2, 3, 4], 4), 2, [b"efgh", b"ijkl"], keys=keys)
            reopened = PrefixStore(root, model="model", block_size=2)
            self.assertEqual(reopened.match([1, 2, 3, 4, 5], computed=2), PrefixExtent(1, 2))
            self.assertEqual(reopened.match([1, 2, 3, 4]), PrefixExtent(0, 1))
            self.assertIsNone(reopened.match([1, 2]))
            self.assertEqual(reopened.file.read_bytes(), b"abcdefghijkl")
            self.assertEqual(reopened.page_index, dict(zip(keys, (0, 2))))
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
