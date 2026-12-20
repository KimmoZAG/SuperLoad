import json
import unittest
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile

from macro.bailian_results import QWEN3_RESULTS, audit_qwen3_replays
from macro.native_serving import REFERENCE_RUN, engine_kwargs
from macro.serving_engine import QWEN3_NZ_WORKER


class NativeServingTest(unittest.TestCase):
    def test_matches_published_engine_without_loading_external_extensions(self):
        root = Path(__file__).resolve().parents[1]
        with ZipFile(root / 'results/deepseek-v2-lite+bailian-to-c/measurements.zip') as archive:
            plan = json.loads(archive.read('public-serving-plan.json'))
            reference = json.loads(archive.read(REFERENCE_RUN))
        options = engine_kwargs(plan, reference)
        self.assertEqual(options['max_num_seqs'], 32)
        self.assertEqual(options['max_model_len'], 17408)
        self.assertEqual(options['kv_cache_memory_bytes'], 6 << 30)
        self.assertTrue(options['async_scheduling'])
        self.assertTrue(options['enable_prefix_caching'])
        self.assertEqual(options['additional_config'], {'enable_kv_nz': True})
        self.assertEqual(options['compilation_config']['cudagraph_capture_sizes'], reference['engine_config']['decode_graph_sizes'])
        self.assertNotIn('kv_transfer_config', options)
        self.assertNotIn('scheduler_cls', options)
        self.assertNotIn('worker_cls', options)

    def test_qwen3_archive_matches_the_opt_in_piecewise_engine(self):
        summary = json.loads((QWEN3_RESULTS / 'summary.json').read_bytes())
        with ZipFile(QWEN3_RESULTS / 'matched-replays.zip') as archive:
            metrics = audit_qwen3_replays(ZipPath(archive), summary)
            plan = json.loads(archive.read('public-serving-plan.json'))
            reference = json.loads(archive.read('superload.json'))
        options = engine_kwargs(plan, reference)
        engine = summary['results']['lmcache']['resolved_engine_config']
        self.assertEqual(options['worker_cls'], QWEN3_NZ_WORKER)
        for key in ('max_num_seqs', 'max_num_batched_tokens', 'kv_cache_memory_bytes', 'async_scheduling'):
            self.assertEqual(options[key], engine[key])
        self.assertEqual(options['compilation_config']['cudagraph_mode'], engine['cudagraph_mode'])
        self.assertEqual(options['compilation_config']['cudagraph_capture_sizes'], engine['cudagraph_capture_sizes'])
        self.assertAlmostEqual(metrics['superload']['ttft_p50_ms'], 627.084073)


if __name__ == '__main__':
    unittest.main()
