# 公开负载的六方法实测

Release 附件含四组负载的回放计划，以及普通 Buffered I/O、CANN 锁页 Buffered I/O 和普通缓冲 Direct I/O 的逐窗口实测。每个配置在昇腾 910B2 上交错执行六种方法、两种到达条件和两轮重复，使用 Longhorn ext4。普通 Buffered I/O 与后两种配置分两个设备分配批次采集，设备型号相同。各配置内的六种方法使用同一设备。 [原始记录与回放计划 Release](https://github.com/KimmoZAG/SuperLoad/releases/tag/results-public-workloads-910b2-2026-11-29) · [附件 SHA-256](../report/public-workloads-results-release.json)

| 公开轨迹 | 实测请求对 | 固定版本下载 |
| --- | ---: | --- |
| Mooncake Conversation | 16 | [conversation_trace.jsonl](https://raw.githubusercontent.com/kvcache-ai/Mooncake/3cca71daccf2a7afb8fe3f0295358f70e3a69fdb/FAST25-release/traces/conversation_trace.jsonl) |
| 百炼 To-B API 自动化 | 11 | [qwen_traceB_blksz_16.jsonl](https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/0b4273a1d8a83935b9d9356e78f95c31f2ac64cf/qwen_traceB_blksz_16.jsonl) |
| 百炼 To-C 交互聊天 | 16 | [qwen_traceA_blksz_16.jsonl](https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/0b4273a1d8a83935b9d9356e78f95c31f2ac64cf/qwen_traceA_blksz_16.jsonl) |
| FreeInference 2026-08-31 | 5 | [2026-08-31.jsonl.zst](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/resolve/2ae3d352d6f7ce83fcdd8d01f1446867ec07a94d/release/2026-08-30_2026-09-05/traces/2026-08-31.jsonl.zst) |

回放沿用 8 GiB HBM、16 GiB DRAM 和 64 GiB 存储的缓存模型，使用 3 秒时间窗和 100 个有请求时间窗的预热。百炼块哈希累积到 512-token 页粒度。FreeInference 沿用链式 ID，按周、模型和提供方划分命名空间，然后选取每个完整页的末尾块。共现计数的分母是预热后有请求的时间窗。低回载量组为 8–32 MiB，高回载量组为 ≥128 MiB。FreeInference 的完整计划包含 12 对，其中高回载量不超过 2 GiB 的 5 对纳入实测。

HBM 就绪时延从请求到达到最后一页 H2D 完成。图表的 P95 为各轮最近秩 P95 的中位数。每轮样本为 5–16 对，最近秩 P95 对应该轮最大值。双请求吞吐按各轮写入 HBM 的总字节数除以累计双请求完成时间计算。每个计时窗口随后验证两项请求的首末页，并核对读取与 HBM 写入的字节数。

## 从固定轨迹重建已发布的计划

从仓库根目录运行，需 Python 3.10+、`curl` 和 `zstd`。重建无需昇腾设备。

```bash
python3 -m experiments rebuild-public-workloads --output runs/public-workloads/rebuilt
```

入口从固定地址下载四组轨迹并核对 SHA-256。FreeInference 另外核对解压后 JSONL 的 SHA-256，流式解析后先生成 12 对完整计划，再应用 2 GiB 上限得到 5 对实测计划。五份计划都与 Release 逐字节一致后才写入输出目录。GitHub Actions 执行同一命令。`--archive` 可指定本地的 Release ZIP。 [固定地址和轨迹 SHA-256](../experiments/public-workloads-sources.json)

## 运行真机对照

下载 Release 附件后，将其解压到 `runs/public-workloads/`。四个负载目录为 `mooncake-conversation`、`qwen-to-b`、`qwen-to-c` 和 `freeinference`。FreeInference 另附 `full-cohort-plan.json`，记录应用 2 GiB 上限前的 12 对样本。

从仓库根目录在已确认空闲的昇腾机器上运行回放。`$WORKLOAD_DIR` 指向解压后的一个负载目录，`$CORPUS` 为生成语料的路径，`$OUTPUT` 为输出目录。将 NUMA 节点设为所用 NPU 对应的节点。

~~~bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -m superload prefix-compare --plan "$WORKLOAD_DIR/plan.json" --corpus "$CORPUS" \
  --io buffered --numa-node "$NUMA_NODE" --seed 20261128 --repeat 2 \
  --storage-label longhorn-ext4 --output "$OUTPUT/buffered.json"
python3 -m superload prefix-compare --plan "$WORKLOAD_DIR/plan.json" --corpus "$CORPUS" \
  --io buffered --host-buffer pinned --seed 20261128 --repeat 2 \
  --storage-label longhorn-ext4 --output "$OUTPUT/buffered-pinned.json"
python3 -m superload prefix-compare --plan "$WORKLOAD_DIR/plan.json" --corpus "$CORPUS" \
  --io direct --seed 20261128 --repeat 2 \
  --storage-label longhorn-ext4 --output "$OUTPUT/direct.json"
~~~

需要探索其他采样参数时，使用 `python3 -m experiments.public_workloads --help` 查看逐轨迹生成入口。此入口接受解压后的 JSONL，并支持用 `--max-high-mib` 设置高回载量上限。
