# Macro 端到端回放协议

## KV 回载链路

SuperLoad 通过 vLLM V1 的外部 KV 连接器恢复请求的前缀。 [vLLM V1 连接器](https://docs.vllm.ai/en/stable/api/vllm/distributed/kv_transfer/kv_connector/v1/base/)

1. **生成快照。** 种子阶段执行完整预填充，将模型生成的 K/V 按 vLLM 块打包为以页组织的快照文件。原生 MLA NZ 布局下，一个文件条带和一个 HBM 块都覆盖 128 个 token。
2. **匹配与回载。** 回放阶段按请求的 token 前缀匹配缓存。vLLM 引用已就绪的设备前缀页，并为缺失的 KV 分配 HBM 块。SuperLoad 从主机缓存或 SSD 读取缺失的 KV，经 H2D 传输和分散写入将数据放入目标 HBM 块。
3. **恢复推理。** 所有 KV 平面写入完成后，连接器上报 `finished_recving`。vLLM 恢复请求，执行剩余的预填充和解码。

## 端到端实验

两组四系统对照均使用单张昇腾 910B2、vLLM-Ascend 0.23.0、BF16 原生 MLA NZ KV、128-token 页和本机 `/tmp` overlay 文件系统。每组内的 SuperLoad、Bidaw、Strata I/O 和 LMCache 使用同一请求计划和引擎配置。

首 token 延迟（TTFT）从客户端提交请求算到收到首个 token，完整响应延迟算到响应结束。每轮只统计计时请求，P95 取排序后的第 `ceil(0.95 × N)` 项。生成吞吐为计时请求的输出 token 总数除以首条计时请求提交至最后一条响应结束的时长。有多轮时，先逐轮计算各项指标，再对同一系统取算术平均。

### 百炼 To-C 生产轨迹回放

按时间读取最早的连续记录，达到 672 条请求和至少 192 个会话后保留末尾同一时间戳的所有记录。这一窗口实际包含 538 个会话。前 129 条预热，其余 543 条计时。匿名区块标识确定性地映射为输入 token，保留共享前缀、到达间隔和每条请求的输入与输出长度。原轨迹的四类请求均纳入回放，模型执行统一使用文本 token。[公开轨迹](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/blob/main/qwen_traceA_blksz_16.jsonl)

使用 DeepSeek-V2-Lite、6 GiB HBM KV 缓存、32 页主机 KV 缓存、84 页回载暂存和最多 32 个并发序列。回放启用异步调度、设备前缀缓存和 `FULL_AND_PIECEWISE` 执行图，分段预填充图覆盖至 8,192 token。SuperLoad 与 LMCache 使用同一批种子前缀和热点页位置。Bidaw 与 Strata I/O 按各自的策略管理主机缓存。

按结果页记录的源码版本构建和运行。下面的 SuperLoad 命令包含该轮使用的历史预填充分组参数。将 `trace` 设为已下载的公开轨迹，启动各轮前检查活动服务进程和 `npu-smi info`，设备空闲后再加载模型。 [四系统结果与复算](results/deepseek-v2-lite+bailian-to-c/README.md)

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
  --strata-io-only --strata-prefetch best_effort \
  --label strata-io-async-keys
replay bidaw "${common[@]}" "${mixed[@]}" --async-mla-nz \
  --bidaw-arrival-prefetch --label bidaw-async
```

### Exgentic v2 智能体轨迹回放

使用 NVIDIA AIPerf 0.15.0 的 Exgentic 请求解码器与固定时间表。从固定版本分片 `0008.parquet` 按记录顺序选取 `tau2_telecom` 下 `tool_calling` 的前 8 个合格会话。每个会话保留最初 90 秒内符合 8,192-token 上下文限制的原始调用，至少保留 5 条。种子页预算为 420 页，所选会话实际使用 392 页。用 GLM-4.7-Flash 的 tokenizer 和聊天模板编码原始消息与工具定义，保留会话内到达间隔及记录的输出 token 数。前 8 条请求预热，后 61 条计时，每轮计时请求共生成 7,769 个 token。 [AIPerf 回放协议](https://docs.nvidia.com/aiperf/v0.15.0/reference/benchmark-datasets#exgentic-agent-trace-replay) · [固定版本数据分片](https://huggingface.co/datasets/Exgentic/agent-llm-traces-v2/blob/4b8ad4ab198438e5a170f9171c19c6a2cf7c1814/data/train/0008.parquet)

使用 GLM-4.7-Flash、1 GiB HBM KV 池、最多 16 个并发序列和每步 1,024 个批次 token 的预算。四个系统均启用异步调度、设备前缀缓存和 `FULL_AND_PIECEWISE` 执行图，捕获大小为 `4 8 12 16 64 128 256 512 1024`。预热结束后通过 `--reset-hbm-prefix-before-measurement` 清空设备前缀，保留连接器缓存。主机 KV 缓存为 32 页，读取暂存或在途读取预算按 84 页的容量对齐，SSD 读取 worker 均为 256。SuperLoad 使用常规异步调度与提前回载完成通知。

结果目录保存公开回放计划、源数据筛选记录、引擎配置和逐请求数据。在仓库根目录运行 `python -m macro.exgentic_results`，可核对各轮的请求、配置与 worker 数，并复算五项指标。 [四系统结果与复算](results/glm-4.7-flash+exgentic-v2/README.md)

## 各系统参数设置

### 主机 KV 共用池

当前 Macro 的原始页回放使用单个 **116 页主机 KV 缓存池**。SSD 读取直接填入缓存槽位，H2D 持有源槽位直到完成。读完的页可以继续驻留。84 页限制在途 SSD 读取量。共用池占用包含已缓存的数据、在途读取和仍被 H2D 引用的数据。SuperLoad 保留分块、读与 H2D 优先级及共享回载，Bidaw 继续按会话复用潜力淘汰，Strata I/O 保留逐层设备事件。LMCache 快照用单个支持 LRU 的 DRAM L1，并用 `default` 预取策略保留 L2 读回的页。

历史归档中的 32 页常驻池和 84 页独立暂存按当时的运行参数解释。当前 Mooncake 入口在 `source.json` 中记录导出的共用池实现校验值。

### SuperLoad

#### 原生 NZ 前缀复用

SuperLoad 默认使用 `--nz-prefix-reuse native`。设备前缀缓存复用已就绪的条带。若首个缺失条带已有其他请求正在回载，消费者可等待完成通知，再匹配仍缺失的条带。等待要求生产者回载规模不超过消费者，连续可匹配的条带至少为 2 且占生产者回载量至少一半。默认等待上限为 500 ms，首次等待确定期限，到期后回载仍缺失的条带。

在途等待对照可用 `--nz-prefix-wait-ms 0` 或 `--nz-prefix-reuse full`，两组均开启 `--device-prefix-cache`。历史的 `hbm`、`staged` 和 `hybrid` 模式需要在种子阶段生成 64-token 半页后缀文件。

公开轨迹的种子阶段默认由 MLA NZ 内核直接生成快照，并按完整因果前缀和逐字节校验建立条带索引。回放时，等价条带共用文件位置和主机缓存键。已有快照可用 `macro.nz_snapshot.index_native_aliases` 补建索引。种子阶段使用 `--native-nz-seed` 可额外记录用于恢复核验的首 token，使用 `--no-native-nz-seed` 可复现历史 ND 转换路径。

#### 回载参数

原生 NZ 回放使用 `--superload-cache raw`。启用 `--superload-async-scatter` 后，连续 H2D 和 AIV 分发提交到同一昇腾执行流。SSD 数据直接读入用于异步 H2D 的锁页缓存。`--early-mla-completion` 在 HBM 写入结束后直接通知异步调度器恢复请求。缓存用热点页初始化并保留新读回的完整 NZ 条带。并行读取为低回载量请求预留主机槽位和在途读盘额度。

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

#### vLLM 与 Macro 共用回载配置

将上述配置保存为 `connector.json`。vLLM 通过 `--kv-transfer-config` 读取其中的配置。Macro 的 `superload` 阶段通过 `--kv-connector-extra-config connector.json` 读取同一文件，也接受只含内部 `kv_connector_extra_config` 字段内容的 JSON 对象。

```bash
python -m macro.sharegpt_serving superload --work /path/to/replay \
  --kv-connector-extra-config connector.json
```

文件中的显式参数覆盖 Macro 的回载默认值，涵盖分块与调度、读盘并行度、主机缓存与校验页、暂存缓冲、AIV 分发和回载观测。Macro 的 `--work` 仍指向回放计划所在目录。模型对应的 KV 布局、图捕获和引擎容量继续用各入口的引擎参数配置。

预测式分块使用 `read_chunk_policy` 对象，包含 `candidates`、`upper_ns`、`history_ns`、`blocking_budget_ns`、`epsilon` 和 `delta`。`upper_ns` 按页数从 1 开始给出读取耗时上界，涵盖裁剪后的尾块。省略 `chunk_pages` 时取最大候选块长。策略的 `read_workers` 记录校准时的 SSD 读取 worker 上限，缺省为 1，运行时须与该值一致。该策略是高回载量请求的唯一选块规则。Macro 也可通过 `--read-chunk-policy summary.json` 直接读取离线定参产出的 `frozen_config`。

`read_chunk_policy` 可以与 `"share_reads": true` 一起配置。共享读取适用于按页存储、无校验编码的整页 KV。调度器先尝试复用在途读块，随后统计到达时仍需独立读盘的低回载量请求。高回载量读块遇到已经在读的页时，风险估计使用可独立提交的页数。联合运行的参数应按相同的共享读取配置校准。

### Bidaw

`--bidaw-arrival-prefetch` 在使用设备前缀缓存时也会在请求到达后启动 SSD 预取，并沿用 Disk-HRRN 和会话缓存。

主机内存命中的请求可立即由 vLLM 按到达顺序安排显存块。存在 SSD 未命中页的请求先进入准备队列，按「原始到达后等待时间 ÷ SSD 未命中页数」排序，后台读完后再参加 vLLM 的显存分配。SSD 读取期间，主机就绪的请求可以继续往显存拷贝。`.jsonl` 的 `host_ready_ms` 记录从提交给 Bidaw 到主机数据齐备的时间，`ready_ms` 记录到显存拷贝完成的时间。

主机缓存以会话为单位淘汰，等待或正在搬运的会话受保护。淘汰分数由该会话过去的加权重用距离、上一轮实际生成的 token 数，以及后台用已发生访问估计的各距离区间命中率共同决定。重用距离以页为单位统计，当前实现使用最近 256 次访问的样本，每累计 64 次访问拟合一次后台估计。回放仍从同一份只读快照加载轨迹历史，回答长度通过本次模型输出在线采样。`--bidaw-disk-hrrn-only` 可复跑已发布的排序对照。

交互式推理可在 `kv_connector_extra_config` 中配置 `policy="bidaw"`、`bidaw_writeback=true`、`path`、`bidaw_cache_pages` 和 `buffer_pages`。`path` 指向本地 SSD 上用于保存当前服务进程 KV 的目录。调用 `AsyncLLM.generate` 时用 `SamplingParams(extra_args={"bidaw_session_id": "…"})` 为同一会话传递稳定 ID。连接器保存已经完成计算的整页 KV，并通过 SSD 副本和主机缓存服务下一轮实际历史。若单请求的 SSD 未命中页超过暂存容量，vLLM 回退到 prefill。服务进程退出时会清理该进程的 SSD 副本。当前支持单设备标准全注意力 KV。

### Strata I/O

两组四系统对照采用 `--strata-io-only` 和 `--strata-prefetch best_effort`，按 vLLM FIFO 顺序准入，沿用 Strata 分层回载，并使用准入时已经就绪的连续主机前缀。

当前 `strata-io` 入口启用 vLLM 的设备前缀缓存和 Strata 调度器。它延后命中未就绪共享前缀的请求，按主机回载量和剩余预填充量组批，并可将回载与已有请求的解码重叠。同步预填充按各层就绪事件读取 KV。主机和外部存储采用有界缓存，支持按需等待、超时和尽力预取。回放默认选用 `wait_complete`，亦可用 `--strata-prefetch best_effort` 跑论文默认策略。在线写入默认采用按访问次数选择的写穿策略，也支持 `--strata-write-policy write_through` 和 `write_back`。预置的历史快照供各方法共用，Strata 使用独立的外部缓存目录记录回放中新产生的 KV。

`--strata-write-threshold` 指定选择性写穿备份一个 KV 页所需的最少前缀访问次数，默认值为 2。

当前端到端路径在独立流上将每层 KV 从锁页主机缓存池直接拷到 HBM，优先使用 CANN 批量异步拷贝。计算流在 attention 读取该层 KV 前等待该层事件。图模式使用 `PIECEWISE` 和 `VLLM_COMPILE`，attention 在分段图之间执行。请求 `FULL_AND_PIECEWISE` 时，vLLM 为 Strata 选择 `PIECEWISE`。共用池要求 CANN 能直接注册主机缓存内存，`strata_backend` 记录 `ascend-pinned-h2d`。历史命令里的 `--strata-scatter-library` 仍可解析。

逐层事件覆盖主机内存到 HBM 的拷贝。连接器要求单设备、单 KV 缓存组、统一的全注意力 KV 块和常规解码，并在每层读取 KV 前执行等待回调。SSD 到主机仍按预取策略处理。未提供 `aclrtMemcpyBatchAsync` 的运行时逐段提交异步拷贝。做端到端对照时，核对各方法实际生效的执行图模式。

使用共用池时，在线写回直接从主机常驻页或本次 D2H 预留的槽位写入 SSD。槽位在写入完成后释放读引用或转为可复用的缓存页。池内空间不足时，只提交已获取槽位的页，缺少外部副本的页仍可通过模型计算得到。

运行时以 `strata-io` 标识新旧两代对照。新产物的 `reload_config.implementation` 为 `strata`，`reloaded_blocks` 记录实际经连接器回载的块数。分组沿用同一份快照中的可复用前缀规模，设备直接命中的请求可以不产生回载事件。已发布的旧结果对应按页布局、合并读和 FIFO。

### LMCache

`macro.lmcache_serving` 使用 vLLM-Ascend 的 `AsyncScheduler` 和 LMCache 的 `LMCacheMPConnector`。通过 `kv_connector_module_path` 加载 `lmcache.integration.vllm.lmcache_mp_connector`，数据传输使用 `lmcache_driven` NPU IPC 路径。LMCache 固定到提交 `d43458ed6cb27a3387ad042ff32b83756c7f1662`，NPU 核心位于主仓库的 `lmcache.npu_ops`。[LMCache 源码](https://github.com/LMCache/LMCache/tree/d43458ed6cb27a3387ad042ff32b83756c7f1662)

LMCache 安装在共享原有 torch、torch-npu、vLLM 和 vLLM-Ascend 的独立 Python 环境。源码构建启用 `BUILD_WITH_ASCEND=1`，构建阶段设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`，并按源码依赖使用 gRPC 1.78.0。无 Git 元数据的源码副本通过 `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE=0.0.0` 生成构建版本。复现以固定源码提交为准。

`kv_consumer` 读取已准备的快照，SSD 使用 `fs_native` 和 Direct I/O。L2 回载直接填充共用 L1 缓存，传输完成后释放读引用，页可继续驻留。回放使用非阻塞查询与 `--read-lease-seconds 300`。每轮记录计时开始及结束时的服务指标，以差值统计实际回载量。

Mooncake 入口为 LMCache 快照回放启用 `--allow-idle-prefetch-progress`。预取控制器空闲时允许队首先查询实际命中，再按现有 L1 分配规则接纳读取。SSD 在途读取上限为 84 页，使用更小的主机 KV 池时降至池容量。

以下命令使用[百炼 To-C 生产轨迹回放](#百炼-to-c-生产轨迹回放)中生成的 `$work` 目录。

首先核对运行计划中的种子前缀及页索引与 SuperLoad 存档一致，再由 LMCache 连接器生成 79 个种子前缀并写入 SSD。LMCache 按前缀键存储 1,295 个不同的 KV 页，对应 SuperLoad 快照的 1,458 个页位置。启动时通过 Direct I/O 将 32 个热点页位置对应的 27 个不同 KV 键载入共用池，随后在预热和计时边界记录池容量及占用。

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

运行 `python -m macro.bailian_results` 可核对归档中的逐请求记录并复算结果。

### SSD 读取并行度

Exgentic v2 回放为 SuperLoad、Bidaw 和 Strata I/O 传入 `--read-workers 256`，并从 LMCache 启动日志核对 `num_read_workers=256`。256 是读取线程池上限。当前回放以 84 页限制在途读取，LMCache 使用等字节的 `read_max_bytes_in_flight`。各系统按自身规则合并读取和管理缓存。
