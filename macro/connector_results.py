"""Audit a stock connector baseline against the existing Bailian E2E cohort."""
import json
import math
import re

from macro.sharegpt_serving import _matches_trace_request, split_warmup, summarize


def summarize_baseline(trials, limit):
    # Reuse the existing latency/throughput estimator, without inventing transfer counters.
    temporary = [[dict(row, storage_bytes=0, cached_pages=0, recovered_pages=0) for row in trial]
                 for trial in trials]
    metrics = summarize(temporary, limit)
    for name in ('storage_bytes', 'cached_pages', 'recovered_pages'):
        metrics.pop(name)
    return metrics


def audit_connector(result, public_plan, reference):
    backend = result['connector_backend']
    connectors = {'mooncake': 'AscendStoreConnector', 'lmcache': 'LMCacheMPConnector'}
    if (backend not in connectors or result['baseline'] != 'vllm-ascend+' + backend
            or result['phase'] != result['baseline']):
        raise ValueError('Unexpected stock connector baseline identity')
    snapshot = backend == 'lmcache' and result.get('snapshot')
    expected_role = 'kv_consumer' if snapshot else 'kv_both'
    if (result['kv_connector'] != connectors[backend]
            or result['kv_role'] != expected_role or result['superload_prefill_coalescing']
            or result['superload_early_completion']):
        raise ValueError('Unexpected stock connector implementation')
    if (backend == 'lmcache' and result['kv_connector_module_path']
            != 'lmcache.integration.vllm.lmcache_mp_connector'):
        raise ValueError('Unexpected LMCache connector module')
    if result['engine_config'] != reference['engine_config']:
        raise ValueError('Requested engine configuration differs from SuperLoad')
    actual = result['resolved_engine_config']
    expected_failure_policy = 'fail' if snapshot else 'recompute'
    if (backend == 'lmcache'
            and (actual['kv_load_failure_policy'] != expected_failure_policy
                 or result['kv_load_failure_policy'] != expected_failure_policy)):
        raise ValueError('Unexpected cache-load recovery policy')
    shared = reference['engine_config']
    if (actual['max_model_len'] != public_plan['max_context']
            or actual['max_num_seqs'] != shared['max_num_seqs']
            or actual['max_num_batched_tokens'] != shared.get('max_num_batched_tokens', public_plan['max_context'])
            or not actual['async_scheduling'] or not actual['enable_prefix_caching']
            or actual['block_size'] != public_plan['block_size']
            or not actual['additional_config']['enable_kv_nz']
            or actual['scheduler'].startswith(('superload.', 'macro.'))):
        raise ValueError('Resolved engine settings differ from the shared configuration')
    capacity = shared.get('kv_cache_memory_mib', 6144) << 20
    if result['kv_cache_memory_bytes'] != capacity or actual['kv_cache_memory_bytes'] != capacity:
        raise ValueError('Different HBM KV capacity')
    if (actual['cudagraph_capture_sizes'] != shared['decode_graph_sizes']
            or not actual['cudagraph_mode'].endswith(shared['requested_cudagraph_mode'])
            or actual['dtype'] != 'torch.bfloat16'
            or actual['model'] != public_plan['model']):
        raise ValueError('Different model, precision or execution graphs')
    if result['warmup_requests'] != public_plan['trace_warmup_requests']:
        raise ValueError('Different warmup split')
    expected = split_warmup(public_plan, result['warmup_requests'])
    for name, sessions in zip(('warmup_trials', 'trials'), expected, strict=True):
        jobs = {job['id']: job for session in sessions for job in session['requests']}
        (rows,) = result[name]
        if len(rows) != len(jobs) or {row['case_id'] for row in rows} != jobs.keys():
            raise ValueError('Different request cohort: ' + name)
        for row in rows:
            if not _matches_trace_request(row, jobs[row['case_id']]):
                raise ValueError('Request shape/arrival differs: ' + row['case_id'])
            if (len(row['token_ms']) != row['output_tokens']
                    or not all(math.isfinite(row[k]) and row[k] >= 0
                               for k in ('arrival_ms', 'ttft_ms', 'finished_ms'))):
                raise ValueError('Invalid request timing: ' + row['case_id'])
    metrics = summarize_baseline(result['trials'], public_plan['max_output'])
    if metrics != result['metrics']:
        raise ValueError('Baseline summary differs from per-request records')
    native_rows = {row['case_id']: row for row in result['trials'][0]}
    superload_rows = reference['trials'][0]
    return {
        'baseline': result['baseline'], 'warmup_requests': result['warmup_requests'],
        'timed_requests': metrics['requests'], 'engine_config': result['engine_config'],
        'metrics': metrics,
        'superload_reference': 'async/superload-async-piecewise-8k.json',
        'superload_improvement_pct': {
            key: (1 if key == 'tokens_per_s' else -1) * 100 * (reference['metrics'][key] / metrics[key] - 1)
            for key in ('ttft_p95_ms', 'tokens_per_s', 'response_p95_ms')},
        'first_token_matches_superload': sum(row['first_token_id'] == native_rows[row['case_id']]['first_token_id']
                                            for row in superload_rows),
        'complete_outputs_match_superload': sum(row['output_sha256'] == native_rows[row['case_id']]['output_sha256']
                                                for row in superload_rows),
    }


def prometheus_counter(payload, name):
    values = re.findall(r'^' + re.escape(name) + r'(?:\{[^\n]*\})? ([0-9.eE+\-]+)(?:\s|$)', payload, re.MULTILINE)
    return sum(float(value) for value in values)


def audit_connector_archive(archive, reference_archive, backend='mooncake'):
    result = json.loads(archive.read('stock/' + backend + '.json'))
    public = json.loads(reference_archive.read('public-serving-plan.json'))
    if json.loads(archive.read('stock/public-serving-plan.json')) != public:
        raise ValueError('Different public replay plan')
    reference = json.loads(reference_archive.read('async/superload-async-piecewise-8k.json'))
    page_bytes = json.loads(reference_archive.read('manifest.json'))['page_bytes']
    if (result['host_cache_payload_bytes'] != 32 * page_bytes
            or result['staging_budget_bytes'] != 84 * page_bytes):
        raise ValueError('Different host cache or staging payload budget')
    if backend == 'mooncake':
        if result['store_config']['global_segment_size'] != 32 * page_bytes:
            raise ValueError('Different Mooncake cache payload budget')
    else:
        args = result['server_args']
        snapshot = result.get('snapshot')
        if snapshot:
            l1 = {item['tag']: item for pos, arg in enumerate(args) if arg == '--l1-manager'
                  for item in [json.loads(args[pos + 1])]}
            pools = {'resident': 32 * page_bytes, 'staging': 84 * page_bytes}
            if set(l1) != pools.keys() or any(
                cfg['size_gb'] * (1 << 30) != pools[name]
                for name, cfg in l1.items()
            ):
                raise ValueError('Different LMCache L1 allocation')
            hot_pages = reference['reload_config']['cached_pages']
            resident_count = len(set(snapshot['hot_pages'].values()))
            if (set(map(int, snapshot['hot_pages'])) != set(hot_pages)
                    or snapshot['direct_io_preflight_bytes'] != page_bytes
                    or any(snapshot[name + '_bytes'] != size for name, size in pools.items())):
                raise ValueError('LMCache snapshot does not match the resident hot pages')
            for phase in ('before-warmup', 'after-warmup', 'after-measured'):
                status = json.loads(archive.read(f'stock/status-{phase}.json'))
                l1_status = status['storage_manager']['l1_managers']
                if (any(l1_status[name]['memory_total_bytes'] != size for name, size in pools.items())
                        or l1_status['resident']['total_object_count'] != resident_count
                        or l1_status['resident']['memory_used_bytes'] != resident_count * page_bytes):
                    raise ValueError('LMCache runtime did not preserve the resident and staging allocations')
        elif float(args[args.index('--l1-size-gb') + 1]) * (1 << 30) != 32 * page_bytes:
            raise ValueError('Different LMCache L1 allocation')
        l2 = json.loads(args[args.index('--l2-adapter') + 1])
        if (l2['read_max_bytes_in_flight'] != 84 * page_bytes
                or l2['type'] != 'fs_native' or not l2['use_odirect']
                or l2['max_capacity_gb'] * (1 << 30) != public['seed_pages'] * page_bytes):
            raise ValueError('Different LMCache storage configuration')
    verification = json.loads(archive.read('stock/verification.json'))
    retrieve = verification['retrieve_request'] if backend == 'mooncake' else verification['second']
    mismatches = 'mismatched_keys' if backend == 'mooncake' else 'mismatched_pages'
    if (not verification['passed'] or not verification['first_token_matches']
            or verification['native_prefix_caching']
            or retrieve['cached_tokens'] < public['block_size']
            or not verification['byte_checks']
            or any(check[mismatches] or check['verified_bytes'] <= 0
                   for check in verification['byte_checks'])):
        raise ValueError('No successful external NZ byte verification')
    summary = audit_connector(result, public, reference)
    log = archive.read('stock/engine.log').decode()
    inspection = json.loads(archive.read('stock/run-inspection.json'))
    if backend == 'mooncake':
        failed = re.findall(r'Failed to put (\d+) keys out of (\d+)', log)
        loads = re.findall(r'Reqid: (\S+), Total tokens \d+, kvpool hit tokens: \d+, need to load: ([1-9]\d*)', log)
        timed_loads = {request for request, _ in loads if request.startswith('mooncake-measured-')}
        summary['cache_diagnostics'] = {
            'failed_put_batches_reported': len(failed),
            'failed_put_key_attempts_reported': sum(int(count) for count, _ in failed),
            'external_load_requests_observed': len({request for request, _ in loads}),
            'timed_external_load_requests_observed': len(timed_loads),
            'ssd_file_bytes_after_run': inspection['ssd_file_bytes_after_run'],
        }
        summary['external_cache_exercised_during_timing'] = bool(timed_loads)
    else:
        progress = [json.loads(line) for line in archive.read('stock/progress.jsonl').splitlines()]
        completed = {row['request_id']: row for row in progress}
        rows = result['warmup_trials'][0] + result['trials'][0]
        if (len(progress) != len(rows) or len(completed) != len(rows)
                or any(completed.get(row['request_id']) != {key: row[key] for key in
                       ('request_id', 'case_id', 'output_tokens', 'finished_ms')} for row in rows)):
            raise ValueError('Completion journal differs from final per-request records')
        snapshots = [archive.read('stock/metrics-after-' + phase + '.prom').decode()
                     for phase in ('warmup', 'measured')]
        metric = 'lmcache_mp_num_chunks_loaded_total'
        loaded = [prometheus_counter(payload, metric) for payload in snapshots]
        l2_metric = 'lmcache_mp_l2_prefetch_load_completed_chunks_total'
        disk_loaded = [prometheus_counter(payload, l2_metric) for payload in snapshots]
        server_log = archive.read('stock/server.log').decode()
        recoveries = re.findall(r'Recovered from KV load failure:\s*(\d+) request\(s\) rescheduled \((\d+) tokens affected\)', log)
        summary['cache_diagnostics'] = {
            'loaded_chunks_after_warmup': loaded[0], 'loaded_chunks_after_measured': loaded[1],
            'loaded_chunks_during_measurement_interval': loaded[1] - loaded[0],
            'l2_loaded_chunks_during_measurement_interval': disk_loaded[1] - disk_loaded[0],
            'allocation_warning_lines': server_log.count('Failed to batched allocate'),
            'store_exception_lines': server_log.count('Cannot store keys due to exception'),
            'retrieve_exception_lines': server_log.count('Cannot retrieve keys due to exception'),
            'retrieve_missing_key_lines': server_log.count('Some keys not found during retrieve!'),
            'load_recompute_events': len(recoveries),
            'load_recompute_request_attempts': sum(int(requests) for requests, _ in recoveries),
            'load_recompute_token_attempts': sum(int(tokens) for _, tokens in recoveries),
            'ssd_file_bytes_after_run': inspection['ssd_file_bytes_after_run'],
        }
        summary['connector_settings'] = {
            'nonblocking_lookup_status': result['nonblocking_lookup_status'],
            'kv_load_failure_policy': result['kv_load_failure_policy'],
            'l1_read_ttl_seconds': int(result['server_args'][result['server_args'].index('--l1-read-ttl-seconds') + 1]),
        }
        if result.get('snapshot'):
            if (recoveries or summary['cache_diagnostics']['retrieve_missing_key_lines']
                    or summary['cache_diagnostics']['retrieve_exception_lines']
                    or re.search(r'\[LMCache GET\].* failed:', server_log)):
                raise ValueError('Aligned LMCache replay recorded a cache-load failure')
            if inspection['ssd_file_bytes_after_run'] != result['snapshot']['snapshot_pages'] * page_bytes:
                raise ValueError('SSD snapshot contents changed during replay')
            summary['snapshot'] = result['snapshot']
        if loaded[1] <= loaded[0]:
            raise ValueError('No completed LMCache external reload observed during measurement interval')
        summary['external_cache_exercised_during_timing'] = True
    summary['interpretation'] = (
        'System comparison under matched inference settings and payload budgets; '
        + ('cache admission failures are included. ' if backend == 'mooncake'
           else 'the same seed prefixes and hot pages are preloaded. ' if result.get('snapshot')
           else 'online cache contents differ. ')
        + 'No isolated reload/scheduler gain is established.')
    return summary
