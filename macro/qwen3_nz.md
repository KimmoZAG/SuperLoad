# Qwen3-8B 百炼 To-C 回放协议

使用单张昇腾 910B2、vLLM-Ascend 0.23.0、CANN 9.1.0，以及支持 Ascend MP 和 `fs_native` Direct I/O 的 LMCache 构建。四组沿用 DeepSeek-V2-Lite 的公开轨迹窗口，各执行 129 条预热及 543 条计时请求。[四系统结果与复算](results/qwen3-8b+bailian-to-c/README.md) · [Qwen3-8B 权重版本](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)

Qwen3 worker 为每层的 K 和 V 分配 128-token、16 元素分组的 BF16 NZ 页。混合批次里的单 token 解码通过页表直接访问 NZ 缓存。预填充按 token 顺序取出前缀，批次内各层共用页号和偏移。LMCache 连接器将同一份 NZ 页注册为整页传输使用的张量视图。[NZ worker](../superload/integrations/qwen3_nz.py) · [LMCache 连接器](../superload/integrations/qwen3_nz_lmcache.py)

设置 `SUPERLOAD_QWEN3_NZ_PAGED_PREFILL=1` 可试用分块预填充直接读取 NZ 页。Qwen3 NZ worker 将页表和原有 KV 缓存视图传给融合注意力 V2，并保留原有的因果掩码。该变量由 worker 启动时读取，适用于使用同一 NZ worker 的 Macro 和 vLLM 回放。

## 准备

设置 `trace`、`model` 和 `ssd_root` 为已下载轨迹、模型及可写 SSD 的本地路径。用同一模型路径准备和回放 LMCache 快照。每轮启动前都检查活动服务进程和 `npu-smi info`。下面的入口在启动前再执行一次检查。

```bash
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trace=/data/qwen_traceA_blksz_16.jsonl
model=/models/Qwen3-8B
ssd_root=/data/local-ssd
work=$(mktemp -d "$ssd_root/qwen3-8b-bailian-to-c.XXXXXX")
archive="$PWD/macro/results/qwen3-8b+bailian-to-c/matched-replays.zip"
scatter="$PWD/build/scatter/lib/libsuperload_scatter.so"
cmake -S superload/hardware/kernels -B build/scatter -DSOC_VERSION=Ascend910B2
cmake --build build/scatter -j4
python3 -m macro.bailian_serving_plan "$trace" --work "$work" --model "$model"
```

## LMCache

使用 LMCache 的 Python 环境执行。快照准备核对种子前缀的位置，回放使用已归档的 SuperLoad 热页位置、256 个 SSD 读取 worker、阻塞式查询及 3,600 秒读锁租约。

```bash
reference=(--plan "$work/serving-plan.json" --reference-archive "$archive"
  --reference-run superload.json --ssd --load-failure-policy fail)
python3 -m macro.lmcache_serving "${reference[@]}" \
  --output "$work/lmcache-seed" --prepare-snapshot
python3 -m macro.lmcache_serving "${reference[@]}" \
  --output "$work/lmcache" --snapshot "$work/lmcache-seed" \
  --blocking-lookup --read-lease-seconds 3600
```

## SuperLoad、Bidaw 和 Strata I/O

三组共用同一次建库的 NZ 快照。计时轮次使用与 LMCache 一致的 32 GiB HBM KV、96 并发序列、12,288 批次 token、异步调度和 PIECEWISE 图，保留各系统的连接器和调度器。

```bash
replay() {
  local check
  check=$(mktemp -d "$work/preflight-$1.XXXXXX")
  python3 -c 'import os, sys; from pathlib import Path; from superload.hardware.preflight import require_idle; require_idle(Path(sys.argv[1])); os.execv(sys.executable, [sys.executable, "-m", "macro.sharegpt_serving", *sys.argv[2:]])' \
    "$check" "$@" --work "$work" --qwen3-gqa-nz
}

replay seed --sync-scheduling --max-num-seqs 32 \
  --prefill-batch-tokens 17408 --kv-cache-memory-mib 6144
common=(--max-num-seqs 96 --prefill-batch-tokens 12288 --kv-cache-memory-mib 32768
  --warmup-requests "$(cat "$work/warmup-count")" --device-prefix-cache --read-workers 256
  --decode-graph --piecewise-prefill-graph --decode-graph-sizes 1 2 4 8 16 32 64 128)
replay superload "${common[@]}" --superload-cache raw --warmup-hot-host-cache \
  --superload-scatter-library "$scatter" --superload-async-scatter --superload-direct-pinned --trace-reload
replay bidaw "${common[@]}" --bidaw-arrival-prefetch
replay strata-io "${common[@]}" --strata-io-only --strata-prefetch best_effort
```

归档中的逐请求输入、有效引擎参数和性能指标可在 CPU 上复算。

```bash
python3 -m macro.bailian_results --model qwen3-8b
```
