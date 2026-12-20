# Macro 历史实验协议

## Mooncake 诊断性补测

`macro.connector_serving` 使用标准 vLLM-Ascend `AsyncScheduler` 和 `AscendStoreConnector`，后端为 Mooncake，角色为 `kv_both`，启用异步回载。不加载 SuperLoad 的连接器、组批调度器或提前完成通知。当前安装版本在无连接器模式下拒绝开启 MLA NZ；`macro.native_serving` 的无连接器入口因此没有产生有效的 NZ 对照结果。

入口先核对完整回放计划与已发布公开计划一致，再对齐同配置 SuperLoad 的模型、BF16、原生 MLA NZ、128-token 页、6 GiB HBM KV、32 并发序列、17,408-token 上下文及批次 token 上限、异步调度、设备前缀缓存和 `FULL_AND_PIECEWISE` 图配置。先回放 129 条预热请求，再回放 543 条计时请求，逐请求保留到达间隔及输入、输出 token 数。

Mooncake 的主机 KV 载荷池为 32 页（121.5 MiB），SSD 暂存预算为 84 页（318.9375 MiB）。连接器按自身规则在线写回和淘汰，不预装 SuperLoad 的文件快照及热点页，因此缓存内容和 I/O 路径是系统差异。SSD offload 使用工作区挂载文件系统；不将其称为本机 NVMe。Mooncake 自身元数据、内部缓冲和进程总 RSS 不包含在载荷预算中，不能据此声称两系统总内存占用相同。

命令中的 `work` 指向已生成的[百炼 To-C 回放计划目录](protocol.md#百炼-to-c-生产轨迹回放)。

```sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn
python3 -m macro.connector_serving --plan "$work/serving-plan.json" \
  --output runs/vllm/mooncake-verify --verify --ssd
python3 -m macro.connector_serving --plan "$work/serving-plan.json" \
  --output runs/vllm/mooncake-bailian-to-c --ssd
```

验证阶段关闭设备前缀缓存，重复执行一条真实输入，逐字节核对 Mooncake 保存及回载的原生 NZ KV，并记录首 token 与完整输出的一致性。字节观察器仅用于功能验证；正式 E2E 启用设备前缀缓存，不安装观察器。入口在启动服务及加载模型前检查服务器进程与 NPU 占用；仅豁免自己启动的 Mooncake master。

原始包同时保存实际引擎配置、Mooncake 配置与 master 参数、逐请求结果、日志、设备检查及框架源码版本。`cached_tokens` 包含设备前缀缓存命中，不能直接解释为 Mooncake 回载量；沿用的大小分组是轨迹中潜在可复用快照页数，也不代表实际外部回载量。复算入口校验请求集合、到达时间、输入输出长度及引擎参数，并重新计算同配置 SuperLoad 的相对变化。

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
