# 公开负载的五方法实测

原始结果与离线复算汇总集中在 [results/public-workloads-2026-11-29](results/public-workloads-2026-11-29/README.md)。

Release 附件含四组负载的回放计划，以及普通 Buffered I/O、CANN 锁页 Buffered I/O 和普通缓冲 Direct I/O 的逐窗口实测。结果使用原生 FIFO、Bidaw、Strata I/O、RR 和 SuperLoad 的逐窗口记录复算。每个配置在昇腾 910B2 上交错执行各方法和两种到达条件，共两轮。运行脚本的存储标签为 `longhorn-ext4`。普通 Buffered I/O 与后两种配置分两个设备批次采集，各配置内的方法使用同一设备。 [原始记录与回放计划 Release](https://github.com/KimmoZAG/SuperLoad/releases/tag/results-public-workloads-910b2-2026-11-29) · [附件 SHA-256](public-workloads-results-release.json)

| 公开轨迹 | 实测请求对 | 固定版本下载 |
| --- | ---: | --- |
| Mooncake Conversation | 16 | [conversation_trace.jsonl](https://raw.githubusercontent.com/kvcache-ai/Mooncake/3cca71daccf2a7afb8fe3f0295358f70e3a69fdb/FAST25-release/traces/conversation_trace.jsonl) |
| 百炼 To-B API 自动化 | 11 | [qwen_traceB_blksz_16.jsonl](https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/0b4273a1d8a83935b9d9356e78f95c31f2ac64cf/qwen_traceB_blksz_16.jsonl) |
| 百炼 To-C 交互聊天 | 16 | [qwen_traceA_blksz_16.jsonl](https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/0b4273a1d8a83935b9d9356e78f95c31f2ac64cf/qwen_traceA_blksz_16.jsonl) |
| FreeInference 2026-08-31 | 5 | [2026-08-31.jsonl.zst](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/resolve/2ae3d352d6f7ce83fcdd8d01f1446867ec07a94d/release/2026-08-30_2026-09-05/traces/2026-08-31.jsonl.zst) |

回放沿用 8 GiB HBM、16 GiB DRAM 和 64 GiB 存储的缓存模型，使用 3 秒时间窗和 100 个有请求时间窗的预热。百炼块哈希累积到 512-token 页粒度。FreeInference 沿用链式 ID，按周、模型和提供方划分命名空间，然后选取每个完整页的末尾块。共现计数的分母是预热后有请求的时间窗。低回载量组为 8–32 MiB，高回载量组为 ≥128 MiB。FreeInference 的完整计划包含 12 对，其中高回载量不超过 2 GiB 的 5 对纳入实测。

HBM 就绪时延从请求到达到最后一页 H2D 完成。图表的 P95 为各轮最近秩 P95 的中位数。每轮样本为 5–16 对，最近秩 P95 对应该轮最大值。双请求吞吐按各轮写入 HBM 的总字节数除以累计双请求完成时间计算。每个计时窗口随后验证两项请求的首末页，并核对读取与 HBM 写入的字节数。

| 公开负载 | 同时到达 | 高回载量请求早到 25 ms |
| --- | --- | --- |
| Mooncake Conversation | [图](figures/method-comparison-mooncake-conversation-0ms.pdf) | [图](figures/method-comparison-mooncake-conversation-25ms.pdf) |
| 百炼 To-B | [图](figures/method-comparison-qwen-to-b-0ms.pdf) | [图](figures/method-comparison-qwen-to-b-25ms.pdf) |
| 百炼 To-C | [图](figures/method-comparison-qwen-to-c-0ms.pdf) | [图](figures/method-comparison-qwen-to-c-25ms.pdf) |
| FreeInference | [图](figures/method-comparison-freeinference-0ms.pdf) | [图](figures/method-comparison-freeinference-25ms.pdf) |

## 从固定轨迹重建已发布的计划

从仓库根目录运行，需 Python 3.10+、`curl` 和 `zstd`。重建无需昇腾设备。

```bash
python3 -m micro.workloads rebuild-public-workloads --output runs/public-workloads/rebuilt
```

入口从固定地址下载四组轨迹并核对 SHA-256。FreeInference 另外核对解压后 JSONL 的 SHA-256，流式解析后先生成 12 对完整计划，再应用 2 GiB 上限得到 5 对实测计划。五份计划都与 Release 逐字节一致后才写入输出目录。GitHub Actions 执行同一命令。`--archive` 可指定本地的 Release ZIP。 [固定地址和轨迹 SHA-256](public-workloads-sources.json)

## 原始运行证据与结果审计

已将容器保留的 17 个计划和测量 JSON 与 Release 逐字节核对，并确认原始输入包里的四份轨迹与固定 SHA-256 一致。仓库保留逐字照录的运行命令、设备预检、两轮完成记录和退出状态。摘录只保留可用于核对实验的行，原始文件和摘录的 SHA-256 分别记录在清单中。 [运行证据摘录](evidence/public-workloads-2026-11-29/excerpts/) · [证据清单](evidence/public-workloads-2026-11-29/manifest.json)

以下命令无需 NPU。它核对发布文件和摘录的校验值，复原留存源码，逐窗验证配置覆盖、种子 `20261128` 对应的执行顺序、读写字节数和首末页回读计数，并把每个配置的两轮窗口数与原始日志的完成记录交叉核对。

```bash
python3 -m micro.workloads audit-public-workloads --output runs/audit/public-workloads.json
```

可用 `--archive` 指定本地 Release ZIP。持有完整 Coder 原件 ZIP 时，可再用 `--original-records /path/to/coder-original-records.zip` 验证原件及摘录关系。审计在本地 Git 缺少源码对象时，从对应 Release 标签获取。

下表统计纳入五方法结果的窗口与回读次数。

| 负载 | 请求对 | 计时窗口 | 记录的首末页回读次数 |
| --- | ---: | ---: | ---: |
| Mooncake Conversation | 16 | 960 | 3,420 |
| 百炼 To-B | 11 | 660 | 2,220 |
| 百炼 To-C | 16 | 960 | 3,360 |
| FreeInference | 5 | 300 | 1,140 |
| 合计 | 48 | 2,880 | 10,140 |

- **设备批次。** 日志中的 `npu-smi 26.0.rc1` 预检显示普通 Buffered I/O 使用 910B2 NPU 5，锁页 Buffered I/O 和 Direct I/O 使用 910B2 NPU 6。Mooncake Conversation 的普通 Buffered I/O 首次只有预检记录，完整两轮在续跑日志中。现有同期记录可核对设备型号和脚本的存储标签。CANN、内核与实际文件系统挂载的同期快照缺失。
- **测量源码。** 原工作区留存的 17 个 `superload/` 源码文件可以逐字节复原。以 `0db1207` 的包目录为基础，换入 `cf80f70` 的 `superload/benchmark/comparison.py`。日志缺少启动时的源码哈希，清单记录的是核查时从原工作区提取的哈希。 [基准源码](https://github.com/KimmoZAG/SuperLoad/commit/0db12071d6bb7cf1813db1c8a8542e1f20feb6a6) · [公开负载支持补丁](https://github.com/KimmoZAG/SuperLoad/commit/cf80f7045ca51e3f2ed60b84cb87787ee5ec5f9d)
- **HBM 校验范围。** 10,140 次是五方法结果中计时窗口的首末页回读次数。现有记录支持检查抽样计数与读取、写入字节数。原始回读字节或摘要，以及清零后全量逐页回读的同批记录缺失。

## 用当前五方法回放

下载 Release 附件后，将其解压到 `runs/public-workloads/`。四个负载目录为 `mooncake-conversation`、`qwen-to-b`、`qwen-to-c` 和 `freeinference`。FreeInference 另附 `full-cohort-plan.json`，记录应用 2 GiB 上限前的 12 对样本。

从仓库根目录在已确认空闲的昇腾机器上运行同一计划。当前入口使用完整 Bidaw、独立 Round Robin 基线和校验页 SuperLoad。[当前方法与预热条件](comparison.md#当前五方法对照) `WORKLOAD_DIR` 指向解压后的一个负载目录，`CORPUS` 为生成语料的路径，`OUTPUT` 为新结果目录。将 NUMA 节点设为所用 NPU 对应的节点。

~~~bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
mkdir -p "$OUTPUT"
cp "$WORKLOAD_DIR/plan.json" "$OUTPUT/plan.json"
python3 -m superload prefix-compare --plan "$WORKLOAD_DIR/plan.json" --corpus "$CORPUS" \
  --io buffered --numa-node "$NUMA_NODE" --seed 20261128 --repeat 2 \
  --storage-label longhorn-ext4 --output "$OUTPUT/buffered.json"
python3 -m superload prefix-compare --plan "$WORKLOAD_DIR/plan.json" --corpus "$CORPUS" \
  --io buffered --host-buffer pinned --seed 20261128 --repeat 2 \
  --storage-label longhorn-ext4 --output "$OUTPUT/buffered-pinned.json"
python3 -m superload prefix-compare --plan "$WORKLOAD_DIR/plan.json" --corpus "$CORPUS" \
  --io direct --seed 20261128 --repeat 2 \
  --storage-label longhorn-ext4 --output "$OUTPUT/direct.json"
python3 -m micro.workloads audit --results "$OUTPUT" --output "$OUTPUT/audit.json"
~~~

需要探索其他采样参数时，使用 `python3 -m micro.workloads.public_workloads --help` 查看逐轨迹生成入口。此入口接受解压后的 JSONL，并支持用 `--max-high-mib` 设置高回载量上限。
