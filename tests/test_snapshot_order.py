import unittest

from test_admission import fixture
from superload.benchmark.admission import compare


def addressed():
    runs = fixture()
    for run in runs.values():
        run["common"]["dynamic_store_mib"] = 102
        for event in run["events"]:
            event["snapshot_page"] = 0
    return runs


class SnapshotOrderTest(unittest.TestCase):
    def test_legacy_and_addressed_logs(self):
        self.assertEqual(compare(fixture())["always"]["steady"]["write_order_check"], "length_only")
        report = compare(addressed())
        self.assertEqual(report["second_touch"]["steady"]["write_order_check"], "snapshot_page")
        self.assertEqual(report["bypass"]["steady"]["write_order_check"], "no_events")

    def test_same_length_different_snapshot(self):
        runs = addressed()
        for event in runs["always"]["events"]:
            if event["event"] == "read":
                event["snapshot_page"] = 51
        with self.assertRaisesRegex(ValueError, "earlier write"):
            compare(runs)

    def test_mixed_or_invalid_pages(self):
        for value in (None, False, -1, 1.5, 52, 51):
            with self.subTest(page=value):
                runs = addressed()
                event = runs["always"]["events"][-1]
                if value is None:
                    del event["snapshot_page"]
                else:
                    event["snapshot_page"] = value
                with self.assertRaisesRegex(ValueError, "snapshot page"):
                    compare(runs)

    def test_overlap_is_not_a_new_write(self):
        runs = addressed()
        events = runs["always"]["events"]
        for rank in (0, 1):
            events.insert(0, dict(events[0], request_id="1", rank=rank, snapshot_page=50))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            compare(runs)
