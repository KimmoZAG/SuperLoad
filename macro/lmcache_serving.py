"""Stock LMCache MP baseline with the published SuperLoad replay configuration."""
import argparse
import asyncio
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener

from macro.connector_serving import dump
from macro.connector_results import summarize_baseline
from macro.lmcache_validation import check_owned_service, collect_observer, install_observer
from macro.native_serving import REFERENCE_RUN, engine_kwargs, load_reference
from macro.serving_engine import GQA_NZ_LAYOUT, resolved_engine_config
from macro.sharegpt_serving import PUBLISHED_RESULTS, generate, public_plan, replay, reset_hbm_prefix_cache, split_warmup
from macro.lmcache_snapshot import seed_object_keys, verify_seed_plan


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def http_snapshot(output, port, name, endpoint='metrics'):
    with build_opener(ProxyHandler({})).open(
        f'http://127.0.0.1:{port}/{endpoint}', timeout=5
    ) as response:
        payload = response.read()
    (output / name).write_bytes(payload)
    return payload


def verify_snapshot_residency(output, port, suffix):
    payload = http_snapshot(output, port, f'status-{suffix}.json', 'status')
    managers = json.loads(payload)['storage_manager']['l1_managers']
    if set(managers) != {'shared'}:
        raise RuntimeError('LMCache must use one shared host KV pool')
    l1 = managers['shared']
    snapshot = json.loads((output / 'hot-pages.json').read_text())
    hot_count = len(set(snapshot['hot_pages'].values()))
    count = l1['total_object_count']
    if (l1['temporary_count'] or count > snapshot['host_pool_pages']
            or (suffix == 'before-warmup' and count != hot_count)):
        raise RuntimeError('Unexpected LMCache shared pool occupancy')


def snapshot_metrics(output, port, name):
    http_snapshot(output, port, name)


async def run(args, plan, reference, page_bytes, port, metrics_port, service_pid, server_args, disk):
    import vllm
    from vllm.config import KVTransferConfig
    from vllm.config.compilation import CompilationMode
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import SamplingParams, RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    options = engine_kwargs(plan, reference)
    if args.verify or args.prepare_snapshot:
        options['enable_prefix_caching'] = False
    if not options['enforce_eager']:
        options['compilation_config']['mode'] = CompilationMode.VLLM_COMPILE
    role = 'kv_consumer' if args.snapshot else 'kv_both'
    if reference['engine_config']['kv_layout'] == GQA_NZ_LAYOUT:
        connector, module = 'Qwen3NZLMCacheConnector', 'superload.integrations.qwen3_nz_lmcache'
    else:
        connector, module = 'LMCacheMPConnector', 'lmcache.integration.vllm.lmcache_mp_connector'
    options['kv_transfer_config'] = KVTransferConfig(
        kv_connector=connector, kv_role=role,
        kv_load_failure_policy=args.load_failure_policy,
        kv_connector_module_path=module,
        kv_connector_extra_config={'lmcache.mp.host': 'grpc://127.0.0.1',
                                   'lmcache.mp.port': port, 'lmcache.mp.mq_timeout': 30.0,
                                   'lmcache.mp.nonblocking_lookup_status': not args.blocking_lookup})
    check_owned_service(args.output, service_pid)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**options))
    try:
        resolved = resolved_engine_config(engine.vllm_config)
        if resolved['scheduler'].startswith(('superload.', 'macro.')):
            raise RuntimeError('Unexpected inference scheduler')
        dump(args.output / 'resolved-engine.json', resolved)
        params = SamplingParams(max_tokens=plan['max_output'], temperature=0,
                                ignore_eos=False, output_kind=RequestOutputKind.DELTA)
        if args.prepare_snapshot:
            params.max_tokens = 1
            from lmcache.v1.distributed.key_codec import encode_fs_filename

            seeds = plan['seed_prompts']
            expected = set()
            for index, job in enumerate(seeds):
                paths = {disk / encode_fs_filename(key)
                         for key in seed_object_keys([job], plan['model'])} - expected
                missing = {path for path in paths if not path.is_file()}
                if missing:
                    await generate(engine, params, job, f'lmcache-seed-{index}', time.perf_counter_ns(), 0)
                    deadline = time.monotonic() + 20
                    while missing:
                        missing = {path for path in missing if not path.is_file()}
                        if missing and time.monotonic() > deadline:
                            raise RuntimeError(f'Seed prefix {index}: {len(missing)} pages did not reach SSD')
                        await asyncio.sleep(0.10)
                expected.update(paths)
                print(f'SNAPSHOT_PREFIX {index + 1}/{len(seeds)}', flush=True)
            present = {path for path in disk.glob('*.data') if path.stat().st_size == page_bytes}
            if present != expected:
                raise RuntimeError(f'Seed snapshot differs: {len(expected - present)} missing, '
                                   f'{len(present - expected)} unexpected')
            dump(args.output / 'snapshot.json', {
                'prefixes': len(seeds), 'pages': len(expected), 'page_bytes': page_bytes,
                'ssd': str(disk),
            })
            print(f'SNAPSHOT_COMPLETE {len(expected)}', flush=True)
            return
        if args.verify:
            await engine.collective_rpc(install_observer)
            job = next(job for session in plan['sessions'] for job in session['requests']
                       if 512 <= len(job['token_ids']) <= 1024)
            params.max_tokens, params.ignore_eos = 8, True
            first = await generate(engine, params, job, 'lmcache-verify-store', time.perf_counter_ns(), 0)
            await asyncio.sleep(2)
            second = await generate(engine, params, job, 'lmcache-verify-load', time.perf_counter_ns(), 0)
            checks = await engine.collective_rpc(collect_observer)
            verification = {
                'baseline': 'vllm-ascend+lmcache', 'native_prefix_caching': False,
                'first': first, 'second': second, 'byte_checks': checks,
                'first_token_matches': first['first_token_id'] == second['first_token_id'],
                'complete_output_matches': first['output_sha256'] == second['output_sha256'],
            }
            verification['passed'] = bool(second['cached_tokens'] and second['cached_tokens'] >= 128
                and verification['first_token_matches'] and checks
                and all(row['verified_bytes'] > 0 and not row['mismatched_pages'] for row in checks))
            dump(args.output / 'verification.json', verification)
            if not verification['passed']:
                raise RuntimeError('LMCache external NZ byte verification failed')
            print('VERIFICATION_PASSED', flush=True)
            return
        warm, measured = split_warmup(plan, plan['trace_warmup_requests'])
        if args.snapshot:
            verify_snapshot_residency(args.output, metrics_port, 'before-warmup')
            job = next(job for session in warm for job in session['requests'] if job['blocks'])
            verify_params = SamplingParams(max_tokens=1, temperature=0, output_kind=RequestOutputKind.DELTA)
            await generate(engine, verify_params, job, 'lmcache-check', time.perf_counter_ns(), 0)
        counts = {'warmup': 0, 'measured': 0}
        with (args.output / 'progress.jsonl').open('w', buffering=1) as progress:
            def completed(row):
                phase = 'warmup' if row['request_id'].startswith('lmcache-warmup-') else 'measured'
                counts[phase] += 1
                progress.write(json.dumps({key: row[key] for key in
                    ('request_id', 'case_id', 'output_tokens', 'finished_ms')}) + '\n')
                if counts[phase] % 64 == 0:
                    print('REPLAY_PROGRESS ' + phase + ' ' + str(counts[phase]), flush=True)
            warm_rows = await replay(engine, params, plan, warm, 'lmcache-warmup', on_request_done=completed)
            snapshot_metrics(args.output, metrics_port, 'metrics-after-warmup.prom')
            if args.snapshot:
                verify_snapshot_residency(args.output, metrics_port, 'after-warmup')
            print('WARMUP_COMPLETE ' + str(len(warm_rows)), flush=True)
            if args.reset_hbm_prefix_before_measurement:
                await reset_hbm_prefix_cache(engine)
            rows = await replay(engine, params, plan, measured, 'lmcache-measured', on_request_done=completed)
            snapshot_metrics(args.output, metrics_port, 'metrics-after-measured.prom')
            if args.snapshot:
                verify_snapshot_residency(args.output, metrics_port, 'after-measured')
    finally:
        engine.shutdown()
    for row in warm_rows + rows:
        row['kv_bytes'] = row['blocks'] * page_bytes
    metrics = summarize_baseline([rows], plan['max_output'])
    result = {
        'phase': 'vllm-ascend+lmcache', 'baseline': 'vllm-ascend+lmcache',
        'vllm_version': vllm.__version__,
        'vllm_ascend_version': importlib.metadata.version('vllm-ascend'),
        'lmcache_version': importlib.metadata.version('lmcache'),
        'engine_config': reference['engine_config'], 'resolved_engine_config': resolved,
        'resolved_scheduler': resolved['scheduler'],
        'kv_connector': connector, 'connector_backend': 'lmcache',
        'kv_connector_module_path': module,
        'kv_role': role, 'superload_prefill_coalescing': False,
        'nonblocking_lookup_status': not args.blocking_lookup,
        'kv_load_failure_policy': args.load_failure_policy,
        'superload_early_completion': False, 'kv_cache_memory_bytes': resolved['kv_cache_memory_bytes'],
        'host_cache_payload_bytes': (args.host_pool_pages if args.snapshot else 32) * page_bytes,
        'staging_budget_bytes': 0 if args.snapshot else 84 * page_bytes,
        'ssd_read_budget_bytes': min(84, args.host_pool_pages) * page_bytes if args.snapshot else 84 * page_bytes,
        'ssd_offload_enabled': args.ssd,
        'snapshot': json.loads((args.output / 'hot-pages.json').read_text()) if args.snapshot else None,
        'ssd_payload_capacity_bytes': public_plan(plan)['seed_pages'] * page_bytes if args.ssd else None,
        'server_args': server_args, 'warmup_requests': len(warm_rows),
        'warmup_trials': [warm_rows], 'trials': [rows], 'metrics': metrics,
        'cohort_definition': 'Published potential snapshot prefix blocks; not actual LMCache reload sizes',
    }
    if args.reset_hbm_prefix_before_measurement:
        result['reset_hbm_prefix_before_measurement'] = True
    if args.allow_idle_prefetch_progress:
        result['allow_idle_prefetch_progress'] = True
    dump(args.output / 'lmcache.json', result)
    dump(args.output / 'public-serving-plan.json', public_plan(plan))
    dump(args.output / 'summary.json', {'baseline': result['baseline'], 'metrics': metrics})
    print('E2E_COMPLETE ' + json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--prepare-snapshot', action='store_true')
    mode.add_argument('--snapshot', type=Path, help='Output of --prepare-snapshot')
    parser.add_argument('--host-pool-pages', type=int, default=116)
    parser.add_argument('--allow-idle-prefetch-progress', action='store_true',
                        help='let snapshot prefetch check for hits when no work is in flight')
    parser.add_argument('--ssd', action='store_true')
    parser.add_argument('--resume-seed-cache', type=Path, help='SSD directory from interrupted preparation')
    parser.add_argument('--blocking-lookup', action='store_true')
    parser.add_argument('--reset-hbm-prefix-before-measurement', action='store_true',
                        help='clear vLLM HBM prefixes after warmup without resetting LMCache')
    parser.add_argument('--read-lease-seconds', type=int, default=300)
    parser.add_argument('--load-failure-policy', choices=('recompute', 'fail'), default='recompute')
    parser.add_argument('--reference-archive', type=Path, default=PUBLISHED_RESULTS / 'measurements.zip')
    parser.add_argument('--reference-run', default=REFERENCE_RUN, help='replay entry inside the reference ZIP')
    args = parser.parse_args()
    if args.reset_hbm_prefix_before_measurement and not args.snapshot:
        parser.error('--reset-hbm-prefix-before-measurement requires replay of a prepared snapshot')
    if args.allow_idle_prefetch_progress and not args.snapshot:
        parser.error('--allow-idle-prefetch-progress requires replay of a prepared snapshot')
    if args.prepare_snapshot and not args.ssd:
        parser.error('--prepare-snapshot requires --ssd')
    if args.resume_seed_cache and (not args.prepare_snapshot or not args.resume_seed_cache.is_dir()):
        parser.error('--resume-seed-cache requires --prepare-snapshot and an existing SSD directory')
    if args.snapshot and (not args.ssd or args.load_failure_policy != 'fail'):
        parser.error('--snapshot requires --ssd and --load-failure-policy fail')
    if args.snapshot and not (args.snapshot / 'snapshot.json').is_file():
        parser.error('--snapshot requires a completed snapshot directory')
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    reference, page_bytes = load_reference(args.reference_archive, plan, args.reference_run)
    if args.snapshot or args.prepare_snapshot:
        verify_seed_plan(plan, args.reference_archive)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    from superload.hardware.preflight import require_idle
    require_idle(args.output)
    os.environ['LMCACHE_TRACK_USAGE'] = 'false'
    if args.verify:
        os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION'] = '1'
    port, http_port = free_port(), free_port()
    server_args = [str(Path(sys.executable).parent / 'lmcache'), 'server', '--host', '127.0.0.1',
                   '--port', str(port), '--http-host', '127.0.0.1', '--http-port', str(http_port),
                   '--chunk-size', '128', '--enable-extra-logging',
                   '--l1-read-ttl-seconds', str(args.read_lease_seconds)]
    disk = None
    if args.snapshot:
        prepared = json.loads((args.snapshot / 'snapshot.json').read_text())
        disk = Path(prepared.get('ssd', args.snapshot / 'ssd')).resolve()
        gib = args.host_pool_pages * page_bytes / (1 << 30)
        config = {'type': 'DRAM', 'tag': 'shared', 'size_gb': gib, 'init_size_gb': gib,
                  'eviction': {'eviction_policy': 'LRU'}}
        server_args += ['--l1-manager', json.dumps(config)]
        config_path = args.output / 'snapshot-config.json'
        dump(config_path, {'plan': str(args.plan.resolve()), 'model': plan['model'],
                           'ssd': str(disk),
                           'page_bytes': page_bytes, 'host_pool_pages': args.host_pool_pages,
                           'report': str(args.output / 'hot-pages.json'),
                           'allow_idle_prefetch_progress': getattr(args, 'allow_idle_prefetch_progress', False),
                           'hot_pages': reference['reload_config']['cached_pages']})
        server_args[:2] = [sys.executable, '-m', 'macro.lmcache_snapshot',
                           '--snapshot-config', str(config_path)]
        server_args += ['--supported-transfer-mode', 'lmcache_driven',
                        '--l2-prefetch-inflight-watermark', '1']
    else:
        pages = 384 if args.prepare_snapshot else 32
        server_args += ['--l1-size-gb', str(pages * page_bytes / (1 << 30)),
                        '--eviction-policy', 'noop' if args.prepare_snapshot else 'LRU']
    if args.ssd:
        if args.resume_seed_cache:
            disk = args.resume_seed_cache.resolve()
        if disk is None:
            disk = args.output / 'ssd'
            disk.mkdir()
        l2 = {'type': 'fs_native', 'base_path': str(disk), 'use_odirect': True,
              'max_capacity_gb': public_plan(plan)['seed_pages'] * page_bytes / (1 << 30),
              'read_max_bytes_in_flight': min(84, args.host_pool_pages) * page_bytes if args.snapshot else 84 * page_bytes,
              'eviction': {'eviction_policy': 'LRU'}}
        if reference['engine_config']['kv_layout'] == GQA_NZ_LAYOUT:
            l2['num_read_workers'] = reference['reload_config'].get('read_workers', 256)
        if args.prepare_snapshot or args.snapshot:
            del l2['eviction']
            server_args += ['--l2-store-policy', 'skip_l1', '--l2-prefetch-policy',
                            'default' if args.snapshot else 'skip_l1']
        server_args += ['--l2-adapter', json.dumps(l2)]
    dump(args.output / 'server-args.json', server_args)
    with (args.output / 'server.log').open('wb') as log:
        server = subprocess.Popen(server_args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            for _ in range(600):
                if server.poll() is not None:
                    raise RuntimeError('LMCache server exited')
                try:
                    with socket.create_connection(('127.0.0.1', port), timeout=0.1):
                        snapshot_metrics(args.output, http_port, 'metrics-before-engine.prom')
                    break
                except OSError:
                    time.sleep(0.1)
            else:
                raise RuntimeError('LMCache server did not become ready')
            asyncio.run(run(args, plan, reference, page_bytes, port, http_port, server.pid, server_args, disk))
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


if __name__ == '__main__':
    main()
