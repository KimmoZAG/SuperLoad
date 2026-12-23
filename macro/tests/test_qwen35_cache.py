import json
import unittest

from macro.qwen35_attention_results import LAYERS
from macro.qwen35_cache_results import inspect, live_pages
from test_qwen35_attention import fixture


def traces():
    rows, steps, ranks = fixture()
    caches = [[], []]
    for rank in (0, 1):
        for n, row in enumerate(rows):
            step = ranks[rank][4*n+3]
            for layer in LAYERS:
                caches[rank].append(dict(wave=row["wave"], rank=rank, layer=layer,
                                         lengths=[row["requests"][0]["prompt_tokens"] + 2, 71],
                                         requests=step["requests"], layout="d"*64, route="pa",
                                         source=["c"*64]*4, cache=["c"*64]*4,
                                         query=["a"*64]*2, outputs=[["a"*64]*2 for _ in range(3)]))
    return rows, steps, ranks, caches


class DeviceCacheTest(unittest.TestCase):
    def test_layout_keeps_only_live_blocks(self):
        self.assertEqual(live_pages([[2, 1, -1], [3, 99]], [129, 128], 4, 128), [[2, 1], [3]])
        for ids in ([1], [2, 2], [-1, 0], [1, 4]):
            with self.assertRaises(ValueError):
                live_pages([ids, [3]], [129, 2], 4, 128)

    def test_source_cache_peer_replay_and_cross_wave_changes_are_distinct(self):
        rows, steps, ranks, caches = traces()
        first = caches[0][0]
        first["cache"][2] = "e"*64
        first["outputs"][1][1] = "f"*64
        first["outputs"][0][0] = "b"*64
        ranks[0][3]["stages"]["3.attention"] = "b"*64
        result = inspect(rows, steps, ranks, caches)
        self.assertEqual(result["routes"], {"pa": 240})
        self.assertEqual(result["source_cache_mismatch"], [["0.4918", 0, 3, "peer_key"]])
        self.assertEqual(result["replay_change"], [["0.4918", 0, 3, 0], ["0.4918", 0, 3, 1]])
        change, = result["comparisons"]["4918"][0]["first_output_change_by_rank"]
        self.assertTrue(change["query"] and change["source"] and change["layout"])
        self.assertFalse(change["cache"])
        for secret in ("a"*64, "e"*64, first["requests"][0]):
            self.assertNotIn(secret, json.dumps(result))

    def test_reject_bad_sequence_length_boundary_and_coverage(self):
        args = traces()
        last = args[-1][1][-1]
        for field, value in [("lengths", [1, 1]), ("route", "?"), ("layer", 3),
                             ("query", ["e"*64, "f"*64]), ("outputs", []), ("layout", "x")]:
            old = last[field]
            last[field] = value
            with self.assertRaises(ValueError):
                inspect(*args)
            last[field] = old
        args[-1][1].pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            inspect(*args)
