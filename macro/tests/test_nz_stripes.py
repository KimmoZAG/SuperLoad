import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from superload.integrations.nz_stripes import FirstStripe, ResidentPage


class NZStripeTest(unittest.TestCase):
    def test_in_place_snapshot_matches_the_normal_conversion(self):
        from macro.nz_stripe_serving import build_nz_snapshot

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
                build_nz_snapshot(variant, in_place=in_place)
                nz = variant / "nz-store"
                outputs.append([(nz / name).read_bytes()
                                for name in ("manifest.json", "kv.bin", "first-stripes.bin")])
                self.assertEqual((nd / "kv.bin").exists(), not in_place)
            self.assertEqual(*outputs)

    def test_first_stripe_covers_the_same_bytes_in_every_channel_group(self):
        layout = FirstStripe(block_tokens=4, tokens=1, plane_bytes=(256, 128))
        page = b"".join(bytes([value]) * 32 for value in range(12))
        self.assertEqual(layout.pack(page), b"\x00" * 32 + b"\x04" * 32 + b"\x08" * 32)
        self.assertEqual(layout.spans(((1024, 256), (4096, 128))), ((1024, 32), (1152, 32), (4096, 32)))
        self.assertEqual(layout.byte_count, 96)

    def test_repair_requires_the_same_snapshot_and_no_writes_past_the_stripe(self):
        resident = ResidentPage(snapshot_page=4)
        self.assertFalse(resident.can_repair(4, 32))
        self.assertEqual(resident.slot_state(4, 32), "intact")
        resident.note_write(1)
        self.assertTrue(resident.can_repair(4, 32))
        self.assertEqual(resident.slot_state(4, 32), "first_stripe_dirty")
        self.assertFalse(resident.can_repair(5, 32))
        self.assertEqual(resident.slot_state(5, 32), "different_page")
        resident.note_write(33)
        resident.note_write(2)
        self.assertFalse(resident.can_repair(4, 32))
        self.assertEqual(resident.slot_state(4, 32), "overwritten_beyond_first_stripe")
