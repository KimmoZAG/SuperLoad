# vLLM-Ascend KV 回载插件

SuperLoad 通过 vLLM V1 的外部 KV 连接器装载对话前缀。当前端到端测量使用单张昇腾 910B2、DeepSeek-V2-Lite、vLLM-Ascend 0.23.0、BF16 原生 MLA NZ KV 和 128-token KV 页。 [vLLM V1 连接器](https://docs.vllm.ai/en/stable/api/vllm/distributed/kv_transfer/kv_connector/v1/base/) · [vLLM-Ascend 发行记录](https://github.com/vllm-project/vllm-ascend/releases)

种子阶段运行完整 prefill，将模型实际生成的 K/V 按 vLLM block 打包到一个 page-first 文件。回放阶段按提示的 token 前缀匹配缓存，从文件读取并分散写入 vLLM 已分配的 HBM block。所有平面拷贝完成后上报 `finished_recving`，引擎随后执行剩余的 prefill 和 decode。

## 原生 NZ 前缀复用

`--nz-prefix-reuse native` 是默认模式。存储快照每 128 个 token 写一个原生 NZ 条带，MLA 内核使用同样大小的 HBM 块。vLLM 的设备前缀缓存负责引用已就绪的条带。连接器按前缀键登记已经提交的外部条带。消费者等待生产者的请求级回载完成事件，随后重新查找缺失条带。生产者回载规模超过消费者时，消费者可继续自己的回载。

用 `full` 可以关闭在途等待策略。若只比较两种模式的在途等待效果，两组均开启 `--device-prefix-cache`。历史的 64-token 页内实验使用 `hbm`、`staged` 或 `hybrid`。复跑该版本时，种子阶段需使用其中一个历史模式生成半页后缀文件。 [百炼 To-C 四系统结果](results/deepseek-v2-lite+bailian-to-c/README.md) · [历史半页分散写入实验](results/nz-prefix-reuse-2026-12-14/README.md)

比较 SSD 读取并行度时，可给原生 NZ SuperLoad、Bidaw 和 Strata I/O 的回放统一传入 `--read-workers 256`，并核对 LMCache 启动日志中的 `num_read_workers=256`。SuperLoad 并行读取使用 `--superload-cache raw`。读取线程池大小是上限。SuperLoad、Bidaw 和 Strata I/O 仍按 84 个 KV 页约束读取缓冲或在途读取量。LMCache 使用等字节的 `read_max_bytes_in_flight`。各系统合并读取的粒度和暂存页释放时机由各自实现决定。

原生 NZ SuperLoad 可用 `--nz-prefix-wait-ms` 限制等待在途共享前缀的时间。生产者回载规模不超过消费者，且与消费者连续匹配的条带数至少为 2 并占生产者回载量至少一半时，消费者才等待。首次等待确定期限。期限到达后，消费者从仍缺失的条带继续回载。设置为 `0` 可禁用在途等待，保留就绪条带的 HBM 复用。省略参数时沿用旧回放所用的请求级等待策略。 `--nz-read-through` 使用同一组种子页初始化等容量的 LRU，之后将读到的完整 NZ 条带保留在主机缓存中。启用并行读取时，低回载量请求可以使用从长读暂存中保留的一块缓冲。

启用 `--nz-canonical-pages` 后，快照先按完整因果前缀定位候选条带，再逐字节比较 128-token 的 NZ 数据。回载从已验证的共同文件位置读取，主机缓存对这些条带使用同一键。数据写入各自的 HBM 目标位置，后续设备前缀复用由 vLLM 完成。建种子和回放时均传入该参数。已有快照可用 `macro.nz_snapshot.index_native_aliases` 加建索引。

原生 NZ 种子默认由服务的 MLA NZ 内核直接写出。公开轨迹的种子阶段可传入 `--native-nz-seed`，额外记录预热请求的无回载首 token，用于核对快照恢复。历史格式可用 `--no-native-nz-seed` 复现 ND 转换路径。

原生 NZ 回放可组合 `--nz-canonical-pages --nz-prefix-wait-ms 500 --decode-graph-prefill-hold-ms 80`。预填充分组要求使用 `--decode-graph` 和 `--early-mla-completion`。估算新请求的 HBM 页需求时，调度器扣除其他请求正在引用的匹配前缀页，空闲队列里的可驱逐页仍计入需求。解码在等待分组期间继续运行。已经完成外部回载的请求可立即进入调度。 `--kv-cache-memory-mib 1024` 设置 1 GiB 的设备 KV 池。

## 百炼 To-C 生产轨迹回放

按时间读取最早的连续记录，达到 672 条请求和至少 192 个会话后保留末尾同一时间戳的所有记录。这一窗口实际包含 538 个会话。前 129 条预热，其余 543 条计时。匿名区块标识确定性地映射为输入 token，保留共享前缀、到达间隔和每条请求的输入与输出长度。原轨迹的四类请求均纳入回放，模型执行统一使用文本 token。吞吐以计时请求输出 token 数除以首条计时请求到达到最后一条响应完成的用时。 [公开轨迹](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/blob/main/qwen_traceA_blksz_16.jsonl)

各系统采用单张昇腾 910B2 和本机 `/tmp` overlay 文件系统，统一使用 128-token KV 页、6 GiB HBM KV 缓存、32 页主机 KV 缓存、84 页回载暂存和最多 32 个并发序列。回放启用异步调度、设备前缀缓存和 `FULL_AND_PIECEWISE` 执行图，分段预填充图覆盖至 8,192 token。SuperLoad 与 vllm-ascend+lmcache 使用同一批种子前缀和热点页位置。Bidaw 与 Strata I/O 按各自的策略管理主机缓存。

在仓库根目录运行以下命令。将 `trace` 设为已下载的公开轨迹。每次真机重放都在同一进程中检查设备和服务进程后再启动。

```bash
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn
trace=runs/input/superload-bailian-traceA-16.jsonl
work=$(mktemp -d /tmp/superload-bailian-to-c.XXXXXX)
scatter="$PWD/build/scatter/lib/libsuperload_scatter.so"
cmake -S superload/hardware/kernels -B build/scatter -DSOC_VERSION=Ascend910B2
cmake --build build/scatter -j4
python3 -m macro.bailian_serving_plan "$trace" --work "$work" --model /models/DeepSeek-V2-Lite

replay() {
  local check
  check=$(mktemp -d "$work/preflight-$1.XXXXXX")
  python3 -c 'import os, sys; from pathlib import Path; from superload.hardware.preflight import require_idle; require_idle(Path(sys.argv[1])); os.execv(sys.executable, [sys.executable, "-m", "macro.sharegpt_serving", *sys.argv[2:]])' "$check" "$@" --work "$work" --mla-nz
}
replay seed --sync-scheduling
common=(--max-num-seqs 32 --device-prefix-cache --warmup-requests "$(cat "$work/warmup-count")")
mixed=(--decode-graph --piecewise-prefill-graph
  --decode-graph-sizes 1 2 3 4 5 6 7 8 16 24 26 28 30 32 64 128 256 512 1024 2048 3072 4096 6144 8192)
replay superload "${common[@]}" "${mixed[@]}" --async-mla-nz \
  --warmup-hot-host-cache --superload-cache raw --superload-scatter-library "$scatter" \
  --superload-async-scatter --superload-direct-pinned --early-mla-completion --trace-reload \
  --prefill-coalesce-seqs 4 --prefill-coalesce-ms 3000 --label superload-async-aligned
replay strata-io "${common[@]}" "${mixed[@]}" --async-mla-nz \
  --strata-io-only --strata-prefetch best_effort --strata-scatter-library "$scatter" \
  --label strata-io-async-keys
replay bidaw "${common[@]}" "${mixed[@]}" --async-mla-nz \
  --bidaw-arrival-prefetch --label bidaw-async
```

`--strata-io-only` 使用 vLLM 的 FIFO 顺序，沿用 Strata 的分层回载。`best_effort` 使用准入时已经就绪的连续主机前缀。`--bidaw-arrival-prefetch` 在启用设备前缀缓存时也会在请求到达后启动 SSD 预取，仍沿用 Disk-HRRN 和会话缓存。

复跑四个系统时使用同一张卡，并复用同一份回放计划。各轮的实测设备和逐请求汇总见[四系统结果与复算](results/deepseek-v2-lite+bailian-to-c/README.md)。

### vllm-ascend+lmcache

`macro.lmcache_serving` 使用 vLLM-Ascend 的 `AsyncScheduler` 和 LMCache 的 `LMCacheMPConnector`。通过 `kv_connector_module_path` 加载 `lmcache.integration.vllm.lmcache_mp_connector`，数据传输使用 `lmcache_driven` NPU IPC 路径。LMCache 固定到提交 `d43458ed6cb27a3387ad042ff32b83756c7f1662`，NPU 核心位于主仓库的 `lmcache.npu_ops`。[LMCache 源码](https://github.com/LMCache/LMCache/tree/d43458ed6cb27a3387ad042ff32b83756c7f1662)

LMCache 安装在共享原有 torch、torch-npu、vLLM 和 vLLM-Ascend 的独立 Python 环境。源码构建启用 `BUILD_WITH_ASCEND=1`，构建阶段设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`，并按源码依赖使用 gRPC 1.78.0。无 Git 元数据的源码副本通过 `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE=0.0.0` 生成构建版本。复现以固定源码提交为准。

首先核对运行计划中的种子前缀及页索引与 SuperLoad 存档一致，再由 LMCache 连接器生成 79 个种子前缀并写入 SSD。LMCache 按前缀键存储 1,295 个不同的 KV 页，对应 SuperLoad 快照的 1,458 个页位置。回放前载入 SuperLoad 所选的 32 个热点页位置，对应 27 个不同的 KV 键。主机分别分配 32 页常驻池（121.5 MiB）和 84 页暂存池（318.9375 MiB）。启动时直接向暂存池读入一页校验 Direct I/O，随后在预热和计时边界记录池容量及占用。

在 LMCache 的 Python 环境中运行以下命令。准备阶段和回放阶段分别检查活动进程和 `npu-smi info`，并在加载模型前再次检查。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn
python -m macro.lmcache_serving --plan "$work/serving-plan.json" \
  --output "$work/lmcache-bailian-seed" --ssd --prepare-snapshot --load-failure-policy fail
python -m macro.lmcache_serving --plan "$work/serving-plan.json" \
  --output "$work/lmcache-bailian-to-c" --ssd --snapshot "$work/lmcache-bailian-seed" \
  --read-lease-seconds 300 --load-failure-policy fail
```

回放使用 `kv_consumer` 读取已准备的快照。SSD 读取采用 `fs_native` 和 Direct I/O，完成回载后的暂存页归还给暂存池。LMCache 使用非阻塞查询和 300 秒读锁租约。共同推理配置与 SuperLoad 一致，按同一到达轨迹回放 129 条预热和 543 条计时请求。记录计时开始和结束时的服务指标，以其差值统计实际回载量。

## vllm-ascend+mooncake 诊断性补测

`macro.connector_serving` 使用标准 vLLM-Ascend `AsyncScheduler` 和 `AscendStoreConnector`，后端为 Mooncake，角色为 `kv_both`，启用异步回载。不加载 SuperLoad 的连接器、组批调度器或提前完成通知。当前安装版本在无连接器模式下拒绝开启 MLA NZ；`macro.native_serving` 的无连接器入口因此没有产生有效的 NZ 对照结果。

入口先核对完整回放计划与已发布公开计划一致，再对齐同配置 SuperLoad 的模型、BF16、原生 MLA NZ、128-token 页、6 GiB HBM KV、32 并发序列、17,408-token 上下文及批次 token 上限、异步调度、设备前缀缓存和 `FULL_AND_PIECEWISE` 图配置。先回放 129 条预热请求，再回放 543 条计时请求，逐请求保留到达间隔及输入、输出 token 数。

Mooncake 的主机 KV 载荷池为 32 页（121.5 MiB），SSD 暂存预算为 84 页（318.9375 MiB）。连接器按自身规则在线写回和淘汰，不预装 SuperLoad 的文件快照及热点页，因此缓存内容和 I/O 路径是系统差异。SSD offload 使用工作区挂载文件系统；不将其称为本机 NVMe。Mooncake 自身元数据、内部缓冲和进程总 RSS 不包含在载荷预算中，不能据此声称两系统总内存占用相同。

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
