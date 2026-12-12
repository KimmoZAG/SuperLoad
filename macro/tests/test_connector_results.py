import copy
import json
import unittest
from zipfile import ZipFile

from macro.connector_results import audit_connector, audit_connector_archive
from macro.sharegpt_serving import PUBLISHED_RESULTS


class ConnectorResultsTest(unittest.TestCase):
    def setUp(self):
        with ZipFile(PUBLISHED_RESULTS / 'measurements.zip') as archive:
            self.plan = json.loads(archive.read('public-serving-plan.json'))
            self.reference = json.loads(archive.read('async/superload-async-piecewise-8k.json'))
        with ZipFile(PUBLISHED_RESULTS / 'mooncake.zip') as archive:
            self.result = json.loads(archive.read('stock/mooncake.json'))

    def test_real_replay_preserves_cohort_and_exposes_cache_failures(self):
        with ZipFile(PUBLISHED_RESULTS / 'measurements.zip') as reference:
            with ZipFile(PUBLISHED_RESULTS / 'mooncake.zip') as archive:
                actual = audit_connector_archive(archive, reference)
        self.assertEqual(actual['baseline'], 'vllm-ascend+mooncake')
        self.assertEqual((actual['warmup_requests'], actual['timed_requests']), (129, 543))
        self.assertGreater(actual['cache_diagnostics']['failed_put_batches_reported'], 0)
        self.assertNotIn('storage_bytes', actual['metrics'])
        self.assertEqual(sum(row['output_tokens'] for row in self.result['trials'][0]), 192118)

    def test_rejects_different_graphs_capacity_and_request_shape(self):
        changes = [
            (lambda result: result['resolved_engine_config'].update(kv_cache_memory_bytes=7 << 30), 'capacity'),
            (lambda result: result['resolved_engine_config'].update(cudagraph_capture_sizes=[1]), 'graphs'),
            (lambda result: result['trials'][0][0].update(output_tokens=1), 'shape/arrival'),
        ]
        for change, message in changes:
            with self.subTest(message=message):
                result = copy.deepcopy(self.result)
                change(result)
                with self.assertRaisesRegex(ValueError, message):
                    audit_connector(result, self.plan, self.reference)

    def test_lmcache_replay_actually_loads_external_chunks(self):
        with ZipFile(PUBLISHED_RESULTS / 'measurements.zip') as reference:
            with ZipFile(PUBLISHED_RESULTS / 'lmcache.zip') as archive:
                actual = audit_connector_archive(archive, reference, 'lmcache')
                result = json.loads(archive.read('stock/lmcache.json'))
        self.assertEqual(actual['baseline'], 'vllm-ascend+lmcache')
        self.assertEqual((actual['warmup_requests'], actual['timed_requests']), (129, 543))
        self.assertGreater(actual['cache_diagnostics']['loaded_chunks_during_measurement_interval'], 0)
        self.assertGreater(actual['cache_diagnostics']['ssd_file_bytes_after_run'], 0)
        self.assertEqual(sum(row['output_tokens'] for row in result['trials'][0]), 192118)


if __name__ == '__main__':
    unittest.main()
