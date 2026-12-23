"""Replay the published trace with stock vLLM-Ascend and no external KV connector."""

import argparse
import asyncio
import importlib.metadata
import json
from pathlib import Path
from zipfile import ZipFile

from macro.sharegpt_serving import PUBLISHED_RESULTS, public_plan, replay, split_warmup, summarize
from macro.serving_engine import GQA_NZ_LAYOUT, QWEN3_NZ_GRAPH_SIZES, QWEN3_NZ_WORKER


REFERENCE_RUN = 'async/superload-async-piecewise-8k.json'


def load_reference(archive_path, plan, reference_run=REFERENCE_RUN):
    with ZipFile(archive_path) as archive:
        reference = json.loads(archive.read(reference_run))
        published_plan = json.loads(archive.read('public-serving-plan.json'))
        candidate = public_plan(plan)
        if reference['engine_config'].get('kv_layout') == GQA_NZ_LAYOUT:
            # These fields name local files. Snapshot preparation verifies the actual prefix keys.
            for key in ('model', 'dataset'):
                candidate.pop(key)
                published_plan.pop(key)
        if candidate != published_plan:
            raise ValueError('Native replay plan differs from the published SuperLoad plan')
        page_bytes = json.loads(archive.read('manifest.json'))['page_bytes']
    if reference['warmup_requests'] != plan['trace_warmup_requests']:
        raise ValueError('Different warmup split')
    return reference, page_bytes


def engine_kwargs(plan, reference):
    config = reference['engine_config']
    if config.get('kv_layout') == GQA_NZ_LAYOUT:
        graph_mode = config.get('requested_cudagraph_mode', 'NONE')
        if graph_mode not in {'NONE', 'PIECEWISE'}:
            raise ValueError('Qwen3 GQA NZ requires eager or PIECEWISE attention')
        compilation = {}
        if graph_mode == 'PIECEWISE':
            compilation = {
                'cudagraph_mode': graph_mode,
                'cudagraph_capture_sizes': config.get('decode_graph_sizes', list(QWEN3_NZ_GRAPH_SIZES)),
            }
        return dict(
            model=plan['model'], tensor_parallel_size=1, dtype='bfloat16',
            enforce_eager=graph_mode == 'NONE', block_size=plan['block_size'],
            enable_prefix_caching=reference['reload_config']['device_prefix_cache'],
            max_model_len=plan['max_context'],
            max_num_batched_tokens=config['max_num_batched_tokens'],
            max_num_seqs=config['max_num_seqs'],
            kv_cache_memory_bytes=config['kv_cache_memory_mib'] << 20,
            async_scheduling=config['async_scheduling'], worker_cls=QWEN3_NZ_WORKER,
            compilation_config=compilation,
        )
    if config['kv_layout'] != 'mla-bf16-nz16' or not config['async_scheduling']:
        raise ValueError('Expected the asynchronous native MLA NZ reference')
    compilation = {'cudagraph_mode': config['requested_cudagraph_mode'],
                   'cudagraph_capture_sizes': config['decode_graph_sizes']}
    return dict(
        model=plan['model'], tensor_parallel_size=1, dtype='bfloat16',
        enforce_eager=not config['decode_graph'], block_size=plan['block_size'],
        enable_prefix_caching=reference['reload_config']['device_prefix_cache'],
        max_model_len=plan['max_context'],
        max_num_batched_tokens=config.get('max_num_batched_tokens', plan['max_context']),
        max_num_seqs=config['max_num_seqs'], kv_cache_memory_bytes=config.get('kv_cache_memory_mib', 6144) << 20,
        async_scheduling=True, additional_config={'enable_kv_nz': True},
        compilation_config=compilation,
    )


def annotate(rows, page_bytes):
    for row in rows:
        # Match the existing result's request cohorts; these bytes are NOT loaded
        # by this baseline. Native APC may reuse HBM; every other token is computed.
        row.update(kv_bytes=row['blocks'] * page_bytes, storage_bytes=0,
                   cached_pages=0, recovered_pages=0)


async def run(args, plan, reference, page_bytes):
    import vllm
    from vllm.config.compilation import CompilationMode
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM

    kwargs = engine_kwargs(plan, reference)
    kwargs['compilation_config']['mode'] = CompilationMode.VLLM_COMPILE
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**kwargs))
    try:
        config = engine.vllm_config
        if config.kv_transfer_config is not None:
            raise RuntimeError('Native baseline unexpectedly has a KV connector')
        scheduler = config.scheduler_config.scheduler_cls
        scheduler_name = scheduler if isinstance(scheduler, str) else scheduler.__module__ + '.' + scheduler.__name__
        if scheduler_name.startswith(('superload.', 'macro.')):
            raise RuntimeError('Native baseline unexpectedly has a custom scheduler')
        params = SamplingParams(max_tokens=plan['max_output'], temperature=0,
                                ignore_eos=False, output_kind=RequestOutputKind.DELTA)
        warm, measured = split_warmup(plan, plan['trace_warmup_requests'])
        warm_rows = await replay(engine, params, plan, warm, 'native-warmup')
        print(f'Native warmup complete: {len(warm_rows)} requests', flush=True)
        rows = await replay(engine, params, plan, measured, 'native-measured')
    finally:
        engine.shutdown()
    annotate(warm_rows, page_bytes)
    annotate(rows, page_bytes)
    metrics = summarize([rows], plan['max_output'])
    controls = {row['case_id']: row for row in reference['trials'][0]}
    result = {
        'phase': 'native-vllm', 'label': 'native-vllm-async-piecewise-8k',
        'vllm_version': vllm.__version__,
        'vllm_ascend_version': importlib.metadata.version('vllm-ascend'),
        'engine_config': reference['engine_config'],
        'resolved_scheduler': scheduler_name,
        'shared_engine_kwargs': {k: v for k, v in kwargs.items() if k != 'compilation_config'},
        'kv_connector': None, 'external_kv_reload': False,
        'superload_prefill_coalescing': False, 'superload_early_completion': False,
        'reference_run': REFERENCE_RUN, 'warmup_requests': len(warm_rows),
        'cohort_definition': 'Published snapshot prefix block counts; native has no external reload',
        'warmup_trials': [warm_rows], 'trials': [rows], 'metrics': metrics,
        'first_token_matches_superload': sum(row['first_token_id'] == controls[row['case_id']]['first_token_id'] for row in rows),
        'complete_output_matches_superload': sum(row['output_sha256'] == controls[row['case_id']]['output_sha256'] for row in rows),
    }
    for name, data in [('native-vllm.json', result), ('public-serving-plan.json', public_plan(plan))]:
        (args.output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    comparison = {
        'model': Path(plan['model']).name,
        'warmup_requests': len(warm_rows), 'timed_requests': len(rows),
        'native_vllm': metrics, 'superload': reference['metrics'],
        'superload_change_pct': {
            key: 100 * (reference['metrics'][key] / metrics[key] - 1)
            for key in ('ttft_p95_ms', 'tokens_per_s', 'response_p95_ms')},
    }
    (args.output / 'summary.json').write_text(json.dumps(comparison, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(comparison), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-archive', type=Path, default=PUBLISHED_RESULTS / 'measurements.zip')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    reference, page_bytes = load_reference(args.reference_archive, plan)
    args.output.mkdir(parents=True, exist_ok=False)
    from superload.hardware.preflight import require_idle
    require_idle(args.output)
    asyncio.run(run(args, plan, reference, page_bytes))


if __name__ == '__main__':
    main()
