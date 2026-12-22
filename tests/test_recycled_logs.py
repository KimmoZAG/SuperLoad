import copy
import unittest

from test_snapshot_order import addressed
from superload.benchmark.admission import compare


def runs():
    data = addressed()
    for run in data.values():
        run["common"].update(eviction="fifo", dynamic_store_mib=51, write_budget_mib=102)
    w0, r0, w1, r1 = data["always"]["events"]
    data["always"]["events"] = [
        w1, dict(w1, request_id="1"), r1,
        w0, dict(w0, request_id="1"), r0,
    ]
    return data


class RecycledLogsTest(unittest.TestCase):
    def test_same_page_different_producer_and_fourth_arm(self):
        data = runs()
        data["adaptive"] = dict(copy.deepcopy(data["always"]), policy="adaptive")
        result = compare(data)
        self.assertEqual(result["adaptive"]["fill"]["writes"], 2)
        self.assertEqual(result["always"]["steady"]["write_order_check"], "latest_snapshot_page")
        self.assertEqual(result["second_touch"]["steady"]["hits"], 1)
        self.assertEqual(result["bypass"]["steady"]["write_order_check"], "no_events")

    def test_different_producer_on_each_rank(self):
        data = runs()
        rows = data["always"]["events"]
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaisesRegex(ValueError, "producer"):
            compare(data)

    def test_partial_overwrite_invalidates_whole_old_extent(self):
        data = runs()
        for run in data.values():
            run["common"].update(eviction="lru", dynamic_store_mib=102)
        for row in data["always"]["events"]:
            if row["request_id"] == "1":
                row["snapshot_page"] = 50
        with self.assertRaisesRegex(ValueError, "intact"):
            compare(data)
        for row in data["always"]["events"]:
            if row["request_id"] == "1":
                row["snapshot_page"] = 51
        self.assertEqual(compare(data)["always"]["steady"]["hits"], 1)

    def test_missing_pages_and_budget_overrun(self):
        data = runs()
        for row in data["always"]["events"]:
            del row["snapshot_page"]
        with self.assertRaisesRegex(ValueError, "snapshot pages"):
            compare(data)
        for limit in (101, True, -1):
            data = runs()
            for run in data.values():
                run["common"]["write_budget_mib"] = limit
            with self.assertRaisesRegex(ValueError, "write budget"):
                compare(data)

    def test_recycling_requires_explicit_opt_in(self):
        for policy in ("append", "bad"):
            data = runs()
            for run in data.values():
                run["common"]["eviction"] = policy
            with self.assertRaisesRegex(ValueError, "overlapping|unknown"):
                compare(data)
