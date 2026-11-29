# 公开负载的六方法实测

Release 附件含四组负载的回放计划，以及普通 Buffered I/O、CANN 锁页 Buffered I/O 和普通缓冲 Direct I/O 的逐窗口实测。每个配置在昇腾 910B2 上交错执行六种方法、两种到达条件和两轮重复，使用 Longhorn ext4。普通 Buffered I/O 与后两种配置分两个设备分配批次采集，设备型号相同。各配置内的六种方法使用同一设备。 [原始记录与回放计划 Release](https://github.com/KimmoZAG/SuperLoad/releases/tag/results-public-workloads-910b2-2026-11-29) · [附件 SHA-256](../report/public-workloads-results-release.json)

| 公开轨迹 | 请求对 | 原始轨迹 |
| --- | ---: | --- |
| Mooncake Conversation | 16 | [conversation_trace.jsonl](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces) |
| 百炼 To-B API 自动化 | 11 | [qwen_traceB_blksz_16.jsonl](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon) |
| 百炼 To-C 交互聊天 | 16 | [qwen_traceA_blksz_16.jsonl](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon) |
| FreeInference 2026-08-31 | 5 | [单日原始轨迹](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/tree/main/release/2026-08-30_2026-09-05/traces) |

回放沿用 8 GiB HBM、16 GiB DRAM 和 64 GiB 存储的缓存模型，使用 3 秒时间窗和 100 个有请求时间窗的预热。百炼块哈希累积到 512-token 页粒度。FreeInference 沿用链式 ID，按周、模型和提供方划分命名空间，然后选取每个完整页的末尾块。共现计数的分母是预热后有请求的时间窗。低回载量组为 8–32 MiB，高回载量组为 ≥128 MiB。FreeInference 的完整计划包含 12 对，其中高回载量不超过 2 GiB 的 5 对纳入实测。

HBM 就绪时延从请求到达到最后一页 H2D 完成。图表的 P95 为各轮最近秩 P95 的中位数。每轮样本为 5–16 对，最近秩 P95 对应该轮最大值。双请求吞吐按各轮写入 HBM 的总字节数除以累计双请求完成时间计算。每个计时窗口随后验证两项请求的首末页，并核对读取与 HBM 写入的字节数。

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

从原始 JSONL 重建计划可用 `python3 -m experiments.public_workloads`。FreeInference 输入为解压后的单日 JSONL，实测计划增加 `--max-high-mib 2048`。
