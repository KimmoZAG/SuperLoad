# vLLM-Ascend KV 回载插件

SuperLoad 通过 vLLM V1 的外部 KV 连接器装载对话前缀。插件使用一张昇腾 NPU、一组标准注意力 KV、连续的 K/V 张量平面和单进程文件写入。对照脚本使用 vLLM 与 vLLM-Ascend 0.23.0、Qwen2.5-3B-Instruct 和 128-token KV 块。 [vLLM V1 连接器](https://docs.vllm.ai/en/stable/api/vllm/distributed/kv_transfer/kv_connector/v1/base/) · [vLLM-Ascend 发行记录](https://github.com/vllm-project/vllm-ascend/releases)

种子阶段运行完整 prefill，将模型实际生成的 K/V 按 vLLM block 打包到一个 page-first 文件。回放阶段按提示的 token 前缀匹配缓存，从文件读取并分散写入 vLLM 已分配的 HBM block。所有平面拷贝完成后上报 `finished_recving`，引擎随后执行剩余的 prefill 和 decode。

## ShareGPT 高并发会话恢复

按固定随机种子对 ShareGPT 会话抽样，每个会话取最后一个符合条件的用户轮次，输入保留该轮用户消息和此前完整的对话历史。两组快照前缀为 2–6 页和 10–15 页，前缀之后的输入不超过 256 token。每批由两组等量组成，先预热 8 条，再计时 32 条。三批的会话互不重叠。到达时间以速率 40 会话/s 的泊松过程生成。

各方法的输出上限均为 16 token，遇到模型结束符可提前返回。种子阶段将历史前缀写入只读快照，回放时由引擎处理本轮输入和生成。吞吐用实际请求数或输出 token 数除以三批计时窗口之和，各窗口从第一条计时请求到达到最后一条完成。

| 方法 | 连接器中的实现 | 主机暂存空间 |
| --- | --- | --- |
| FIFO | 按提交顺序完成整请求，每次最多读 2 页 | 3 × 28 页 |
| Round Robin | 读侧在 2 页分块边界轮转 | 3 × 28 页 |
| Bidaw | 内存命中直接进入就绪路径，SSD 未命中按 Disk-HRRN 预取，按会话预测主机缓存淘汰 | 共 84 页 |
| Strata I/O | Strata 调度器、分层 LRU、SSD 预取、逐层设备分发、在线 KV 回写 | 84 页，加匹配预算的动态主机缓存 |
| Libra | 请求内按 4 页分段，用双缓冲重叠读取与拷贝，模型执行启用 Libra 混合组批 | 2 × 42 页 |
| SuperLoad | 读和 H2D 优先推进低回载量请求，高回载量用递进分块，设备侧用异步 H2D 与 AIV 分发 | 3 × 22 页读盘缓冲及 16 页锁页缓冲 |

所有方法共用模型、请求计划、Direct I/O、84 页主机负载暂存预算和 32 页主机 KV 缓存。SuperLoad、FIFO、Round Robin 和 Libra 缓存同一组原始 KV 页。Bidaw 按会话动态保留原始 KV 页，Strata I/O 使用动态 LRU 缓存。统一启用设备前缀缓存、同步排批和解码图，最大并发序列数为 32。

当前 `libra` 入口将就绪解码请求放到本轮前面，再按解码请求数、平均上下文长度和此前批次耗时为 prefill 分配 token。`--libra-tbt-ms` 设置相邻输出 token 间隔的目标，默认 100 ms。调度器用模型执行步骤的墙钟耗时更新预算。新结果的 `reload_config.implementation` 为 `libra-mixed-batches`，`--libra-batch-stats` 可输出 `*-batches.jsonl` 记录每批的实际组成、预算与耗时。旧结果中的 `libra` 对应双缓冲回载。 [Libra §4.2–4.3](https://www.usenix.org/system/files/nsdi26-ruan-libra.pdf#page=9)

当前 `strata-io` 入口启用 vLLM 的设备前缀缓存和 Strata 调度器。它延后命中未就绪共享前缀的请求，按主机回载量和剩余预填充量组批，并可将回载与已有请求的解码重叠。同步预填充按各层就绪事件读取 KV。主机和外部存储采用有界缓存，支持按需等待、超时和尽力预取。回放默认选用 `wait_complete`，亦可用 `--strata-prefetch best_effort` 跑论文默认策略。在线写入默认采用按访问次数选择的写穿策略，也支持 `--strata-write-policy write_through` 和 `write_back`。预置的历史快照供各方法共用，Strata 使用独立的外部缓存目录记录回放中新产生的 KV。

Strata 需要先构建设备侧 scatter，方法见 [NPU 内核构建](../docs/library.md#在-hbm-中分发离散页)。默认加载 `build/scatter/lib/libsuperload_scatter.so`，也可设置环境变量 `SUPERLOAD_STRATA_SCATTER_LIBRARY`，或为单次 Macro 回放传入 `--strata-scatter-library`。CANN 支持映射主机内存时，AIV 直接从映射地址读取。其他环境使用锁页暂存和 AIV 分发，日志的 `strata_backend` 记录实际后端。可用 `--strata-host-mapping mapped` 强制使用直接映射。

运行时以 `strata-io` 标识新旧两代对照。新产物的 `reload_config.implementation` 为 `strata`，`reloaded_blocks` 记录实际经连接器回载的块数。分组沿用同一份快照中的可复用前缀规模，设备直接命中的请求可以不产生回载事件。已发布的旧结果对应按页布局、合并读和 FIFO。

从仓库根目录生成三批计划。以下命令使用第一批。其余两批分别将 `work` 改为 `batch-02` 和 `batch-03`。装载 CANN 环境并构建 scatter 库后，在各次 `seed` 和负载启动前检查进程和设备占用。

```bash
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn
root=runs/vllm/sharegpt-resume
python3 -m macro.sharegpt_resume --output "$root" \
  --model /models/Qwen2.5-3B-Instruct \
  --dataset /models/datasets/ShareGPT/ShareGPT_V3_unfiltered_cleaned_split.json
work="$root/batch-01"
scatter="$PWD/build/scatter/lib/libsuperload_scatter.so"
replay() {
  local check
  check=$(mktemp -d "$work/preflight-$1.XXXXXX")
  python3 -c 'import os, sys; from pathlib import Path; from superload.hardware.preflight import require_idle; require_idle(Path(sys.argv[1])); os.execv(sys.executable, [sys.executable, "-m", "macro.sharegpt_serving", *sys.argv[2:]])' "$check" "$@"
}
replay seed --work "$work" --max-num-seqs 32
common=(--work "$work" --max-num-seqs 32 --decode-graph
  --decode-graph-sizes 1 2 3 4 5 6 7 8 10 12 16 24 32
  --sync-scheduling --device-prefix-cache --cache-pages 32 --warmup-requests 8)
for method in fifo chunk-rr bidaw libra; do
  replay "$method" "${common[@]}"
done
replay strata-io "${common[@]}" --strata-scatter-library "$scatter"
replay superload "${common[@]}" --superload-cache raw --chunk-pages 16 --min-chunk-pages 2 \
  --superload-scatter-library "$scatter" --superload-async-scatter
python3 -m macro.sharegpt_serving audit --work "$work"
```

`public-serving-plan.json` 保存请求、会话和快照统计，不包含输入 token ID。各策略的 JSON 保存逐请求时延和输出摘要，`*-loads.jsonl` 保存连接器完成事件及校验页结果。

引擎对照可用 `--max-num-seqs` 设置最大并发序列数，用 `--decode-graph` 启用昇腾的解码图，预填充仍走常规执行。用 `--label` 区分同目录下的配置。ShareGPT 回放中的 SuperLoad 默认将高回载量读取从 8 页递减到 2 页，低回载量读取用 6 页块。用 `--chunk-pages`、`--min-chunk-pages` 和 `--short-chunk-pages` 调整这些值。跨策略比较应使用相同的引擎参数。

## Bidaw 双队列与主机缓存

主机内存命中的请求可立即由 vLLM 按到达顺序安排显存块。存在 SSD 未命中页的请求先进入准备队列，按「原始到达后等待时间 ÷ SSD 未命中页数」排序，后台读完后再参加 vLLM 的显存分配。SSD 读取期间，主机就绪的请求可以继续往显存拷贝。`.jsonl` 的 `host_ready_ms` 记录从提交给 Bidaw 到主机数据齐备的时间，`ready_ms` 记录到显存拷贝完成的时间。

主机缓存以会话为单位淘汰，等待或正在搬运的会话受保护。淘汰分数由该会话过去的加权重用距离、上一轮实际生成的 token 数，以及后台用已发生访问估计的各距离区间命中率共同决定。重用距离以页为单位统计，当前实现使用最近 256 次访问的样本，每累计 64 次访问拟合一次后台估计。回放仍从同一份只读快照加载轨迹历史，回答长度通过本次模型输出在线采样。`--bidaw-disk-hrrn-only` 可复跑已发布的排序对照。

交互式推理可在 `kv_connector_extra_config` 中配置 `policy="bidaw"`、`bidaw_writeback=true`、`path`、`bidaw_cache_pages` 和 `buffer_pages`。`path` 指向本地 SSD 上用于保存当前服务进程 KV 的目录。调用 `AsyncLLM.generate` 时用 `SamplingParams(extra_args={"bidaw_session_id": "…"})` 为同一会话传递稳定 ID。连接器保存已经完成计算的整页 KV，并通过 SSD 副本和主机缓存服务下一轮实际历史。若单请求的 SSD 未命中页超过暂存容量，vLLM 回退到 prefill。服务进程退出时会清理该进程的 SSD 副本。当前支持单设备标准全注意力 KV。

## 引擎配置

连接器使用 `chunk_pages` 和 `min_chunk_pages` 设置递进式分块的上界和下界。每接纳一个低回载量请求，后续高回载量读取的块大小就减半，最低降到下界。连续两轮没有新低回载量请求时，下一块恢复到上界。具体触发条件见 [回载库](../docs/library.md#变块大小)。

在已安装 SuperLoad 的 vLLM-Ascend 进程中，可将下列 JSON 传给 `--kv-transfer-config`，或作为 Python `KVTransferConfig` 的参数。路径指向种子阶段生成的目录。对照模式把 `policy` 设为 `fifo`，其余参数保持一致。

```json
{
  "kv_connector": "SuperLoadConnector",
  "kv_connector_module_path": "superload.integrations.vllm_ascend",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "path": "/absolute/path/to/prefix-store",
    "mode": "load",
    "io": "direct",
    "policy": "superload",
    "chunk_pages": 2,
    "short_pages": 6
  }
}
```

[六方法结果](results/sharegpt-resume-2026-12-08/README.md)包含逐批汇总、逐请求记录和回读结果。
