import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from macro.nz_snapshot import build_nz_snapshot, index_native_aliases
from micro.ablations.nz_prefix_reuse import PairedScheduler
from superload import CPU, Geometry, ReloadScheduler
from superload.integrations.nz_stripes import NZ_STRIPE_TOKENS, NZPage, NZPrefixKey, PendingNZStripes
from superload.integrations.prefix_store import PrefixStore, nz_prefix_keys, page_keys, prefix_key


class NZPrefixTest(unittest.TestCase):
    def test_in_place_snapshot_matches_the_normal_conversion(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            outputs = []
            for in_place in (False, True):
                variant = work / str(in_place)
                nd = variant / "nd-store"
                nd.mkdir(parents=True)
                manifest = {"layout": [["plane", [128, 1, 32], "torch.bfloat16", 8192]],
                            "prefixes": {"prefix": {"first_page": 0, "blocks": 2}}}
                (nd / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                original = b"".join(bytes([value % 256]) * 32 for value in range(512))
                (nd / "kv.bin").write_bytes(original)
                build_nz_snapshot(variant, in_place=in_place, legacy_suffixes=True)
                nz = variant / "nz-store"
                outputs.append([(nz / name).read_bytes()
                                for name in ("manifest.json", "kv.bin", "suffixes.bin")])
                self.assertEqual((nd / "kv.bin").exists(), not in_place)
            self.assertEqual(*outputs)

    def test_native_snapshot_writes_only_complete_128_token_stripes(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            nd = work / "nd-store"
            nd.mkdir()
            stripe_bytes = NZ_STRIPE_TOKENS * 32 * 2
            manifest = {"block_size": NZ_STRIPE_TOKENS,
                        "layout": [["plane", [NZ_STRIPE_TOKENS, 1, 32], "torch.bfloat16", stripe_bytes]],
                        "prefixes": {"prefix": {"first_page": 0, "blocks": 2}}}
            (nd / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            rows = [bytes([row % 256]) * 32 + bytes([255 - row % 256]) * 32
                    for row in range(2 * NZ_STRIPE_TOKENS)]
            (nd / "kv.bin").write_bytes(b"".join(rows))
            build_nz_snapshot(work)
            nz = work / "nz-store"
            output = json.loads((nz / "manifest.json").read_bytes())
            self.assertEqual(output["nz_stripe_tokens"], NZ_STRIPE_TOKENS)
            self.assertNotIn("nz_prefix", output)
            self.assertFalse((nz / "suffixes.bin").exists())
            expected = b"".join(
                row[group:group + 32]
                for start in (0, NZ_STRIPE_TOKENS)
                for group in (0, 32)
                for row in rows[start:start + NZ_STRIPE_TOKENS]
            )
            self.assertEqual((nz / "kv.bin").read_bytes(), expected)

    def test_native_aliases_require_identical_kv_bytes_and_the_original_manifest(self):
        size = NZ_STRIPE_TOKENS
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = PrefixStore(root, model="test", block_size=size, create=True, indexed=True)
            store.page_bytes = 16
            seeds = []
            for tail, payloads in ((3, b"abc"), (4, b"aBd")):
                tokens = [1] * size + [2] * size + [tail] * size
                store.append(prefix_key(tokens, 3 * size), 3,
                             (bytes([value]) * store.page_bytes for value in payloads),
                             keys=page_keys(tokens, size, 3))
                seeds.append({"token_ids": tokens, "blocks": 3})
            metadata = json.loads(store.manifest.read_bytes()) | {"nz_stripe_tokens": size}
            store.manifest.write_text(json.dumps(metadata), encoding="utf-8")
            self.assertEqual(index_native_aliases(root, reversed(seeds)), {3: 0})
            self.assertEqual(store.read_native_aliases(), {3: 0})
            store.manifest.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different KV snapshot"):
                store.read_native_aliases()

    def test_in_flight_sharing_waits_for_matching_producers_and_releases_failures(self):
        pending = PendingNZStripes()
        pending.record("producer", (b"shared", b"donor tail"), (4, 5))
        self.assertTrue(pending.should_wait("consumer", b"shared", 2))
        self.assertFalse(pending.should_wait("producer", b"shared", 2))
        self.assertFalse(pending.should_wait("consumer", b"shared", 1))
        self.assertFalse(pending.should_wait("consumer", b"another prefix", 2))
        pending.discard_invalid({7})
        self.assertTrue(pending.should_wait("consumer", b"shared", 2))
        pending.discard_invalid({5})
        self.assertFalse(pending.should_wait("consumer", b"shared", 2))
        pending.record("other", (b"shared",), (6,))
        self.assertTrue(pending.should_wait("consumer", b"shared", 1))
        pending.discard("other")
        self.assertFalse(pending.should_wait("consumer", b"shared", 1))

    def test_bounded_wait_requires_a_contiguous_prefix_and_never_extends_its_deadline(self):
        pending = PendingNZStripes(max_wait_ms=12)
        pending.record("producer", (b"shared", b"also shared", b"private"), (3, 4, 5))
        equivalent = (b"shared", b"also shared", b"other")
        with patch("superload.integrations.nz_stripes.monotonic_ns", return_value=0):
            self.assertFalse(pending.should_wait_for_prefix("consumer", (b"shared", b"different", b"tail")))
            self.assertTrue(pending.should_wait_for_prefix("consumer", equivalent))
        pending.discard_invalid({5})
        pending.record("later", equivalent, (6, 7, 8))
        with patch("superload.integrations.nz_stripes.monotonic_ns", return_value=11_999_999):
            self.assertTrue(pending.should_wait_for_prefix("consumer", equivalent))
        with patch("superload.integrations.nz_stripes.monotonic_ns", return_value=12_000_000):
            self.assertFalse(pending.should_wait_for_prefix("consumer", equivalent))
        pending.discard("consumer")
        self.assertTrue(pending.should_wait_for_prefix("consumer", equivalent))

    def test_prefix_key_includes_the_entire_causal_history_at_the_boundary(self):
        first = [0, 1, 2, 3, 4, 5, 6, 7]
        branch = [0, 1, 2, 3, 4, 5, 8, 9]
        other_context = [1, 0, 2, 3, 4, 5, 6, 7]
        self.assertEqual(nz_prefix_keys(first, 4, 2, 1, 1), nz_prefix_keys(branch, 4, 2, 1, 1))
        self.assertNotEqual(nz_prefix_keys(first, 4, 2, 1, 1), nz_prefix_keys(other_context, 4, 2, 1, 1))

    def test_in_flight_prefix_reads_only_the_target_suffix_and_keeps_the_donor(self):
        layout = NZPage(4, 1, (256, 128))
        donor = b"".join(bytes([value]) * 32 for value in range(12))
        target = bytearray(donor)
        layout.restore(target, layout.pack(donor), b"B" * layout.suffix_bytes)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "kv.bin"
            suffix = Path(directory) / "suffixes.bin"
            path.write_bytes(donor + target)
            suffix.write_bytes(layout.pack(donor, suffix=True) + layout.pack(target, suffix=True))
            geometry = Geometry(layers=1, heads=1, head_dim=1, tokens=192, dtype_bytes=1)
            storage = CPU()
            with storage, storage.allocate(layout.page_bytes * 2) as address, PairedScheduler(
                    path, geometry=geometry, device=storage, chunk_pages=1, buffer_pages=2, buffer_count=1,
                    stripe_path=suffix, stripe_bytes=layout.suffix_bytes, byte_staging=True, nz_page=layout) as queue:
                queue.pair_in_flight = True
                a = queue.submit_mixed((0,), (((address, layout.page_bytes),),),
                                       logical_pages=1, prefix_keys=(NZPrefixKey(b"common", b"donor"),))
                try:
                    self.assertTrue(queue.donor_started.wait(4))
                    b = queue.submit_mixed((1,), (((address + layout.page_bytes, layout.page_bytes),),),
                                           logical_pages=1, prefix_keys=(NZPrefixKey(b"common", b"target"),))
                finally:
                    queue.consumer_submitted.set()
                first, second = a.result(timeout=4), b.result(timeout=4)
                self.assertEqual(first.storage_bytes, layout.page_bytes)
                self.assertEqual(second.storage_bytes, layout.suffix_bytes)
                self.assertEqual(second.shared_prefix_bytes, layout.prefix_bytes)
                self.assertEqual(second.bytes_copied, layout.page_bytes)
                self.assertEqual(storage.download(address, layout.page_bytes * 2), donor + target)

    def test_hbm_prefix_combines_with_a_suffix_from_the_raw_host_cache(self):
        class Device(CPU):
            copy = staticmethod(CPU.upload)

        layout = NZPage(4, 2, (256, 128))
        donor = bytes(range(128)) * 3
        target = bytearray(donor)
        layout.restore(target, layout.pack(donor), b"T" * layout.suffix_bytes)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "kv.bin"
            suffix = Path(directory) / "suffixes.bin"
            path.write_bytes(donor + target)
            suffix.write_bytes(layout.pack(donor, suffix=True) + layout.pack(target, suffix=True))
            geometry = Geometry(layers=1, heads=1, head_dim=1, tokens=192, dtype_bytes=1)
            device = Device()
            with device, device.allocate(layout.page_bytes * 2) as address, ReloadScheduler(
                    path, geometry=geometry, device=device, chunk_pages=1, buffer_pages=2, buffer_count=1,
                    stripe_path=suffix, stripe_bytes=layout.suffix_bytes, byte_staging=True, nz_page=layout,
                    cached_pages=(1,)) as queue:
                first = ((address, 256), (address + 256, 128))
                second = tuple((value + layout.page_bytes, size) for value, size in first)
                queue.submit_scattered((0,), (first,)).result(timeout=4)
                queue.copy_nz_prefix(first, second)
                result = queue.submit_mixed((1,), (layout.spans(second, suffix=True),),
                                            logical_pages=1).result(timeout=4)
                self.assertEqual(result.storage_bytes, 0)
                self.assertEqual(result.host_suffix_bytes, layout.suffix_bytes)
                self.assertEqual(result.bytes_copied, layout.suffix_bytes)
                self.assertEqual(device.download(address, layout.page_bytes * 2), donor + target)
