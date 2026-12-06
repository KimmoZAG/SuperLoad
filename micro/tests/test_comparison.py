import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from micro.workloads.comparison_data import METHODS, methods_for, verify_bytes
from superload.benchmark.comparison import execute, measure
from superload.dataset.corpus import LAYOUTS, generate, make_plan, open_corpus, page_bytes, read_spans
from superload.dataset.geometry import Geometry
from superload.dataset.prefix import GEOMETRY


class ComparisonTest(unittest.TestCase):
    def test_current_comparison_includes_round_robin_full_bidaw_and_parity_superload(self):
        geometry = Geometry(layers=2, heads=1, head_dim=2, tokens=4)
        pair = {"timestamp_ms": 0, "small": [0], "large": list(range(16, 0, -1))}
        plan = {"schema": 1, "workload": "tool-agent-comparison", "page_bytes": geometry.page_bytes,
                "pairs": [pair], "file_page_hashes": list(range(17))}
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(corpus=directory, device="cpu", io="buffered", chunk_blocks=2, repeat=1,
                                   seed=42, pair_limit=None, storage_label="test")
            with (patch("superload.benchmark.comparison.GEOMETRY", geometry),
                  patch("superload.schemes.superload.GEOMETRY", geometry),
                  patch("superload.schemes.superload.PAGE", geometry.page_bytes)):
                for contention in (False, True):
                    result = measure(args, plan, b"plan", contention=contention, full_readback=True)
                    self.assertEqual(methods_for(result), METHODS)
                    self.assertEqual(result["method_configs"]["chunk-rr"],
                                     {"policy": "round-robin", "chunk_blocks": 2})
                    self.assertEqual(result["method_configs"]["libra"],
                                     {"policy": "fifo", "implementation": "libra-reload",
                                      "chunk_blocks": 2, "buffer_count": 2})
                    rows = result["trials"][0]
                    self.assertEqual({row["method"] for row in rows}, set(METHODS))
                    for row in rows:
                        method = row["method"]
                        for role, request in row["requests"].items():
                            verify_bytes(request, len(pair[role]), geometry.page_bytes, method, result)
                        if method == "libra":
                            for request in row["requests"].values():
                                self.assertGreaterEqual(request["pipeline_overlap_ns"], 0)
                        if method == "bidaw" and row["gap_ms"] == 0:
                            self.assertEqual(row["requests"]["small"]["cached_pages"], 1)
                        if method == "superload" and "large" in row["requests"]:
                            self.assertGreater(row["requests"]["large"]["recovered_pages"], 0)

    def test_round_robin_admits_a_late_request_at_the_next_chunk_boundary(self):
        size = GEOMETRY.page_bytes
        now = 0
        calls = []

        def load(pages, address):
            nonlocal now
            calls.append((pages, address // size))
            now += len(pages) * 10_000_000
            amount = len(pages) * size
            return {"storage_bytes": amount, "hbm_bytes": amount}

        pair = {"small": [0], "large": [1, 2, 3, 4, 5, 6]}
        with patch("superload.benchmark.comparison.time.perf_counter_ns", side_effect=lambda: now):
            result, _ = execute(pair, 25, "chunk-rr", SimpleNamespace(load=load), 0, chunk_blocks=2)
        self.assertEqual(calls, [((1, 2), 1), ((3, 4), 3), ((0,), 0), ((5, 6), 5)])
        self.assertEqual(result["requests"]["small"]["queue_ms"], 15)

    def test_page_first_coalesces_consecutive_blocks(self):
        spans = make_plan("page-first", GEOMETRY, [1, 2, 5], 10)
        self.assertEqual([span.size for span in spans], [2 * GEOMETRY.page_bytes, GEOMETRY.page_bytes])

    def test_materialized_subset_keeps_the_full_corpus_offsets(self):
        geometry = Geometry(layers=2, heads=1, head_dim=2, tokens=4)
        seed = 1729
        pages, count = [3, 1], 5

        def write_at(fd, data, offset):
            os.lseek(fd, offset, os.SEEK_SET)
            self.assertEqual(os.write(fd, data), len(data))

        with TemporaryDirectory() as temp:
            directory = Path(temp)
            with patch("superload.dataset.corpus.write_at", side_effect=write_at):
                generate(directory, geometry, seed, page_count=count, pages=pages)
            manifest = json.loads((directory / "manifest.json").read_bytes())
            self.assertEqual(manifest["materialized_pages"], [1, 3])
            for layout in LAYOUTS:
                fd = open_corpus(directory, layout, geometry, "buffered", page_count=count)
                wanted = pages + [4]
                output = bytearray(len(wanted) * geometry.page_bytes)
                try:
                    read_spans(fd, memoryview(output), make_plan(layout, geometry, wanted, count))
                finally:
                    os.close(fd)
                self.assertEqual(output, b"".join(page_bytes(seed, page, geometry.page_bytes) for page in pages)
                                 + bytes(geometry.page_bytes))
