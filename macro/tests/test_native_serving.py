import json
import unittest
from pathlib import Path
from zipfile import ZipFile

from macro.native_serving import REFERENCE_RUN, engine_kwargs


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


if __name__ == '__main__':
    unittest.main()
