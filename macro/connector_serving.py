"""Stock vLLM-Ascend/Mooncake NZ validation and matched production-trace replay."""
import argparse
import asyncio
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from macro.native_serving import annotate, engine_kwargs, load_reference
from macro.sharegpt_serving import PUBLISHED_RESULTS, generate, public_plan, replay, split_warmup, summarize


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def checked_idle(directory, service_pid=None):
    from superload.hardware.preflight import snapshot
    others = snapshot(directory)
    allowed = {service_pid} if service_pid is not None else set()
    rows = [line.split(None, 3) for line in (directory / 'processes-before.txt').read_text().splitlines()]
    for _ in range(len(rows)):
        for pid, parent, *_ in rows:
            if int(parent) in allowed:
                allowed.add(int(pid))
    unknown = [row for row in others if row[0] not in allowed]
    if unknown:
        raise RuntimeError('Paused: another server task is present: ' + repr(unknown))


def connector_kwargs(plan, reference, verification=False):
    from vllm.config import KVTransferConfig
    options = engine_kwargs(plan, reference)
    options['kv_transfer_config'] = KVTransferConfig(
        kv_connector='AscendStoreConnector', kv_role='kv_both',
        kv_connector_extra_config={'backend': 'mooncake', 'load_async': True})
    if verification:
        options['enable_prefix_caching'] = False
    return options


def install_byte_observer(worker):
    """Observe stock connector copies during validation only; keep its policy intact."""
    import torch
    from superload.hardware.device import Ascend
    from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group
    connector = get_kv_transfer_group().connector_worker
    backend = connector.m_store
    reader = Ascend(torch.npu.current_device())
    saved = {}
    stats = {'stored_keys': 0, 'retrieved_keys': 0, 'verified_bytes': 0, 'mismatched_keys': []}
    connector._baseline_byte_check = stats
    put, get = backend.put, backend.get

    def observed_put(keys, addresses, sizes):
        for key, pointers, widths in zip(keys, addresses, sizes, strict=True):
            saved[key] = [reader.download(int(pointer), int(width)) for pointer, width in zip(pointers, widths, strict=True)]
            stats['stored_keys'] += 1
        return put(keys, addresses, sizes)

    def observed_get(keys, addresses, sizes):
        result = get(keys, addresses, sizes)
        for key, pointers, widths in zip(keys, addresses, sizes, strict=True):
            actual = [reader.download(int(pointer), int(width)) for pointer, width in zip(pointers, widths, strict=True)]
            stats['retrieved_keys'] += 1
            if key not in saved or actual != saved[key]:
                stats['mismatched_keys'].append(key)
            else:
                stats['verified_bytes'] += sum(widths)
        return result

    backend.put, backend.get = observed_put, observed_get
    return {'observer_installed': True}


def collect_byte_observer(worker):
    from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group
    return get_kv_transfer_group().connector_worker._baseline_byte_check


async def run(args, plan, reference, page_bytes, service_pid):
    import vllm
    from vllm.config.compilation import CompilationMode
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM

    options = connector_kwargs(plan, reference, args.verify)
    options['compilation_config']['mode'] = CompilationMode.VLLM_COMPILE
    # Ignore only the support process created by this runner, never other jobs.
    checked_idle(args.output, service_pid)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**options))
    try:
        config = engine.vllm_config
        scheduler = config.scheduler_config.get_scheduler_cls()
        scheduler_name = scheduler.__module__ + '.' + scheduler.__name__
        if scheduler_name.startswith(('superload.', 'macro.')):
            raise RuntimeError('Unexpected custom inference scheduler')
        resolved = {
            'model': config.model_config.model, 'dtype': str(config.model_config.dtype),
            'max_model_len': config.model_config.max_model_len,
            'max_num_seqs': config.scheduler_config.max_num_seqs,
            'max_num_batched_tokens': config.scheduler_config.max_num_batched_tokens,
            'async_scheduling': config.scheduler_config.async_scheduling,
            'block_size': config.cache_config.block_size,
            'enable_prefix_caching': config.cache_config.enable_prefix_caching,
            'kv_cache_memory_bytes': getattr(config.cache_config, 'kv_cache_memory_bytes', None),
            'cudagraph_mode': str(config.compilation_config.cudagraph_mode),
            'cudagraph_capture_sizes': config.compilation_config.cudagraph_capture_sizes,
            'additional_config': config.additional_config, 'scheduler': scheduler_name,
        }
        dump(args.output / 'resolved-engine.json', resolved)
        params = SamplingParams(max_tokens=plan['max_output'], temperature=0, ignore_eos=False,
                                output_kind=RequestOutputKind.DELTA)
        if args.verify:
            await engine.collective_rpc(install_byte_observer)
            job = next(job for session in plan['sessions'] for job in session['requests']
                       if 512 <= len(job['token_ids']) <= 1024)
            params.max_tokens = 8
            params.ignore_eos = True
            first = await generate(engine, params, job, 'mooncake-verify-store', time.perf_counter_ns(), 0)
            await asyncio.sleep(1)
            second = await generate(engine, params, job, 'mooncake-verify-load', time.perf_counter_ns(), 0)
            if not second['cached_tokens'] or second['cached_tokens'] < plan['block_size']:
                raise RuntimeError('No external cache hit with native prefix caching disabled')
            byte_checks = await engine.collective_rpc(collect_byte_observer)
            result = {'baseline': 'vllm-ascend+mooncake', 'passed': True,
                      'native_prefix_caching': False, 'kv_layout': 'mla-bf16-nz16',
                      'byte_checks': byte_checks,
                      'first_token_matches': first['first_token_id'] == second['first_token_id'],
                      'complete_output_matches': first['output_sha256'] == second['output_sha256'],
                      'store_request': first, 'retrieve_request': second}
            result['passed'] = result['first_token_matches'] and all(
                check['verified_bytes'] > 0 and not check['mismatched_keys'] for check in byte_checks)
            dump(args.output / 'verification.json', result)
            if not result['passed']:
                raise RuntimeError('External NZ KV bytes differ from the saved pages')
            print('VERIFICATION_PASSED external_cached_tokens=' + str(second['cached_tokens']), flush=True)
            return
        warm, measured = split_warmup(plan, plan['trace_warmup_requests'])
        warm_rows = await replay(engine, params, plan, warm, 'mooncake-warmup')
        print('WARMUP_COMPLETE ' + str(len(warm_rows)), flush=True)
        rows = await replay(engine, params, plan, measured, 'mooncake-measured')
    finally:
        engine.shutdown()
    annotate(warm_rows, page_bytes)
    annotate(rows, page_bytes)
    # No per-request transfer-byte interface is exposed by this stock connector.
    # These zeros are retained only for the shared summary helper; do not publish
    # them as measured storage/cache byte counts.
    from macro.connector_results import summarize_baseline
    metrics = summarize_baseline([rows], plan['max_output'])
    for key in ['storage_bytes', 'cached_pages', 'recovered_pages']:
        for row in warm_rows + rows:
            row.pop(key)
    result = {
        'phase': 'vllm-ascend+mooncake', 'baseline': 'vllm-ascend+mooncake',
        'vllm_version': vllm.__version__, 'vllm_ascend_version': importlib.metadata.version('vllm-ascend'),
        'engine_config': reference['engine_config'], 'resolved_scheduler': scheduler_name,
        'kv_connector': 'AscendStoreConnector', 'connector_backend': 'mooncake', 'kv_role': 'kv_both',
        'superload_prefill_coalescing': False, 'superload_early_completion': False,
        'kv_cache_memory_bytes': resolved['kv_cache_memory_bytes'],
        'host_cache_payload_bytes': 32 * page_bytes, 'staging_budget_bytes': 84 * page_bytes,
        'ssd_offload_enabled': args.ssd, 'ssd_quota_bytes': 64 << 30 if args.ssd else None,
        'resolved_engine_config': resolved,
        'store_config': json.loads((args.output / 'mooncake-config.json').read_text()),
        'master_args': json.loads((args.output / 'master-args.json').read_text()),
        'warmup_requests': len(warm_rows), 'warmup_trials': [warm_rows],
        'trials': [rows], 'metrics': metrics,
        'cohort_definition': 'Published potential snapshot prefix blocks; not actual Mooncake reload sizes',
    }
    dump(args.output / 'mooncake.json', result)
    dump(args.output / 'public-serving-plan.json', public_plan(plan))
    dump(args.output / 'summary.json', {'baseline': result['baseline'], 'metrics': metrics})
    print('E2E_COMPLETE ' + json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--ssd', action='store_true', help='Enable stock Mooncake SSD offload on the run filesystem')
    parser.add_argument('--reference-archive', type=Path, default=PUBLISHED_RESULTS / 'measurements.zip')
    args = parser.parse_args()
    if args.verify:
        # The byte observer is trusted local validation code sent only to our worker.
        # Production E2E does not install the observer or enable function serialization.
        os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION'] = '1'
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    reference, page_bytes = load_reference(args.reference_archive, plan)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    from superload.hardware.preflight import require_idle
    require_idle(args.output)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    config = {'metadata_server': 'P2PHANDSHAKE', 'protocol': 'ascend', 'device_name': '',
              'master_server_address': '127.0.0.1:' + str(port),
              'global_segment_size': 32 * page_bytes, 'local_buffer_size': 84 * page_bytes,
              'preferred_segment': True, 'prefer_alloc_in_same_node': True}
    if args.ssd:
        disk = args.output / 'ssd'
        disk.mkdir()
        config.update(enable_ssd_offload=True, ssd_offload_path=str(disk), local_buffer_size=0)
        os.environ['MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES'] = str(84 * page_bytes)
        os.environ['MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES'] = str(64 << 30)
        os.environ['MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE'] = str(64 << 30)
        os.environ['MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY'] = 'lru'
        os.environ['MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS'] = '1'
    dump(args.output / 'mooncake-config.json', config)
    os.environ['MOONCAKE_CONFIG_PATH'] = str(args.output / 'mooncake-config.json')
    os.environ['HCCL_INTRA_ROCE_ENABLE'] = '1'
    # Oversized atomic puts can leave incomplete allocations. Bound their lifetime
    # instead of letting those allocations pin this deliberately small pool for 600 s.
    master_args = ['mooncake_master', '--rpc_port', str(port), '--client_ttl=300',
                   '--eviction_high_watermark_ratio=0.7', '--eviction_ratio=0.3',
                   '--put_start_discard_timeout_sec=1', '--put_start_release_timeout_sec=2',
                   '--enable_offload=' + str(args.ssd).lower(),
                   '--offload_on_evict=' + str(args.ssd).lower()]
    dump(args.output / 'master-args.json', master_args)
    with (args.output / 'master.log').open('wb') as log:
        master = subprocess.Popen(master_args,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            for _ in range(100):
                if master.poll() is not None:
                    raise RuntimeError('Mooncake master exited')
                try:
                    with socket.create_connection(('127.0.0.1', port), timeout=0.1):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise RuntimeError('Mooncake master not ready')
            asyncio.run(run(args, plan, reference, page_bytes, master.pid))
        finally:
            if master.poll() is None:
                os.killpg(master.pid, signal.SIGTERM)
                try:
                    master.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(master.pid, signal.SIGKILL)
                    master.wait()


if __name__ == '__main__':
    main()
