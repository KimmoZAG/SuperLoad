"""Offline checks for retained, published experiment artifacts (standard library only)."""
import hashlib
import argparse
import json
import math
import os
import sys
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile


def summaries_equal(actual, expected):
    # Python 3.12 changed float summation; allow rounding at the last few bits.
    # Shapes, counts, strings and other metadata still compare exactly.
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            summaries_equal(actual[key], expected[key]) for key in actual)
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(map(summaries_equal, actual, expected))
    if isinstance(actual, float) and isinstance(expected, float):
        return math.isclose(actual, expected, rel_tol=1e-14, abs_tol=0)
    return actual == expected


def audit(root, release_dir=None):
    catalog = json.loads((root / 'docs/test-data.json').read_text(encoding='utf-8'))
    for record in catalog['archives']:
        path = root / record['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256'], path
        with ZipFile(path) as archive:
            assert archive.testzip() is None, path
            assert len(archive.namelist()) == record['members'], path
            for name in archive.namelist():
                if name.endswith('.json'):
                    json.loads(archive.read(name))
        print('OK archive:', record['path'])
        if 'summary' in record:
            sys.path.insert(0, str(root))
            from micro.workloads.summarize_results import summarize_archive
            release = json.loads((root / record['release_manifest']).read_text(encoding='utf-8'))
            expected = summarize_archive(path, release)
            actual = json.loads((root / record['summary']).read_text(encoding='utf-8'))
            assert summaries_equal(actual, expected), record['summary']
            print('OK recomputed summary:', record['summary'])
    for record in catalog['releases']:
        spec = json.loads((root / record['manifest']).read_text(encoding='utf-8'))
        assert len(spec['sha256']) == 64 and int(spec['sha256'], 16) >= 0
        assert spec['tag'] and spec['asset']
        if 'local_archive' in record:
            path = root / record['local_archive']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == spec['sha256'], path
            local_spec = json.loads((path.parent / 'release.json').read_text(encoding='utf-8'))
            assert local_spec == spec, path.parent / 'release.json'
            print('OK vendored release:', record['manifest'])
        elif release_dir is None:
            print('PINNED, attachment not checked:', record['manifest'])
        else:
            path = release_dir / spec['tag'] / spec['asset']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == spec['sha256'], path
            with ZipFile(path) as archive:
                assert archive.testzip() is None, path
            print('OK release attachment:', spec['asset'])
    folder = root / 'macro/results/deepseek-v2-lite+bailian-to-c'
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    assert summary['schema_version'] == 2 and summary['workload'] == 'bailian-to-c'
    assert summary['model'] == 'DeepSeek-V2-Lite'
    assert (summary['sessions'], summary['warmup_requests'], summary['requests_per_replay'],
            summary['output_tokens']) == (538, 129, 543, 192118)
    assert summary['metrics'].keys() == {'superload', 'bidaw', 'strata-io', 'vllm-ascend+lmcache'}
    metric_fields = {'ttft_p95_ms', 'tokens_per_s', 'response_p95_ms', 'ttft_mean_ms', 'response_mean_ms'}
    for result in summary['metrics'].values():
        assert result.keys() == metric_fields | {'source'}
        assert all(math.isfinite(result[key]) and result[key] > 0 for key in metric_fields)
        assert result['source'].endswith('.json')
    sys.path.insert(0, str(root))
    from macro.bailian_results import audit_matched_replays
    with ZipFile(folder / 'matched-replays.zip') as archive:
        audit_matched_replays(ZipPath(archive), summary)
    print('OK recomputed DeepSeek E2E summary: four systems, 129 warmup + 543 timed requests')
    with ZipFile(folder / 'measurements.zip') as archive:
        plan = json.loads(archive.read('public-serving-plan.json'))
        assert plan['model'].split('/')[-1] == 'DeepSeek-V2-Lite'
        assert plan['trace_warmup_requests'] == 129
        assert sum(len(s['requests']) for s in plan['sessions']) == 672
        from macro.connector_results import audit_connector_archive
        with ZipFile(folder / 'lmcache.zip') as connector_archive:
            audit_connector_archive(connector_archive, archive, 'lmcache')
        print('OK historical lmcache archive: cohort/configuration, NZ byte verification, cache diagnostics')

    # Reverse scan: every archive on disk under micro/ must be catalogued, so a new
    # measurements.zip cannot be published without a SHA-256 entry.
    catalogued = {record['path'] for record in catalog['archives']}
    on_disk = {str(item.relative_to(root)).replace(os.sep, '/')
               for item in (root / 'micro').rglob('*.zip')}
    missing = sorted(on_disk - catalogued)
    assert not missing, f'archives missing from docs/test-data.json: {missing}'
    print(f'OK reverse scan: {len(on_disk)} micro archives on disk, all catalogued')
    uncatalogued_macro = sorted({str(item.relative_to(root)).replace(os.sep, '/')
                                 for item in (root / 'macro').rglob('*.zip')} - catalogued)
    if uncatalogued_macro:
        print('WARNING macro archives not catalogued:', *uncatalogued_macro, sep='\n  ')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-dir', type=Path, help='Cache containing TAG/ASSET files')
    args = parser.parse_args()
    audit(Path(__file__).resolve().parents[1], args.release_dir)
