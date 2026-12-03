# vLLM-Ascend 六种回载策略的端到端对照

在一张 Ascend 910B2 上，使用同一版连接器、vLLM 0.23.0+empty、vLLM-Ascend 0.23.0 和 Qwen2.5-3B-Instruct，回放同一份 ShareGPT 的八条请求。每条生成 16 个 token。六种方法共用实际模型 KV 文件、计划到达时刻、Direct I/O 和 378 MiB 主机缓冲预算。先按 Bidaw、Strata I/O、Libra、SuperLoad、FIFO、Round Robin 的顺序运行，再按反序运行。每次启动预热一轮、测量三轮。每种方法有 48 个计时请求，共 288 个。

| 方法 | 读与拷贝策略 | 主机缓冲 |
| --- | --- | --- |
| FIFO | 按提交顺序完成整请求，按 9 MiB 分块传输 | 3 × 126 MiB |
| Round Robin | 每完成一次分块读取就轮转到下一就绪请求，每块最多 9 MiB，H2D 按读取完成顺序拷贝 | 3 × 126 MiB |
| Bidaw Disk-HRRN | 按等待时间与回载块数之比派发整请求 | 1 × 378 MiB |
| Strata I/O | 整请求 FIFO，合并文件中连续的 KV 页 | 1 × 378 MiB |
| Libra | 整请求 FIFO，使用双缓冲流水传输 18 MiB 分块 | 2 × 189 MiB |
| SuperLoad | 读和 H2D 均优先派发低回载量请求的 9 MiB 分块 | 3 × 126 MiB |

## 实测结果

以客户端提交为起点，分别计算收到首 token 和输出流结束的延迟。P95 取每种方法六轮合并样本的最近秩。每种方法的 48 条样本包含 30 条低回载量请求（9–27 MiB）和 18 条高回载量请求（144–180 MiB）。生成吞吐用六轮总生成量除以六轮总耗时，每轮从第一次提交计至最后一个请求结束。

| 方法 | 总体首 token P95 (ms) | 低回载量首 token P95 (ms) | 高回载量首 token P95 (ms) | 完成 P95 (ms) | 生成吞吐 (token/s) | 首 token 一致 | 16-token 一致 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIFO | 1562.31 | 1562.31 | 1606.19 | 2737.09 | 46.77 | 48/48 | 48/48 |
| Round Robin | 1548.17 | 710.82 | 1585.81 | 2699.03 | 47.26 | 48/48 | 48/48 |
| Bidaw Disk-HRRN | 1686.23 | 876.88 | 1808.32 | 2839.15 | 44.80 | 48/48 | 45/48 |
| Strata I/O | 1632.43 | 1632.43 | 1723.90 | 2808.79 | 45.22 | 48/48 | 48/48 |
| Libra | 1442.40 | 1442.40 | 1442.50 | 2635.24 | 47.93 | 48/48 | 48/48 |
| SuperLoad | 1529.28 | 572.35 | 1577.73 | 2637.48 | 47.55 | 48/48 | 48/48 |

在相同分块和缓冲配置下，RR 将低回载量组的首 token P95 从 FIFO 的 1,562.31 ms 降到 710.82 ms，降低 54.5%。SuperLoad 将该指标进一步降到 572.35 ms，比 RR 低 19.5%。Libra 的总体首 token P95 最低，生成吞吐最高。相比 Libra，SuperLoad 的总体首 token P95 高 6.0%，吞吐低 0.8%，完成 P95 相差 2.24 ms。

全部 288 个计时请求的命中 token 数和回载字节数均符合计划，首 token 均与完整 prefill 一致。285 个完整序列一致。3 次差异都出现在 Bidaw 对同一条 18 MiB 回载请求的重复测量中，其计时保留在结果中。12 个预热轮共从设备读回并逐字节核对 6.75 GiB KV。

## 原始记录与复算

[测量包](measurements.zip)包含公开请求计划、完整 prefill 的输出指纹、12 次启动的逐请求计时、连接器事件、KV 页清单、引擎版本和实际运行源码。[汇总 JSON](summary.json)同时提供逐请求 TTFT 中位数、每轮吞吐及输出不一致的请求 ID。

从仓库根目录解包，使用测量时的源码离线复算。完成延迟 P95 由原始记录中的 `finished_ms - arrival_ms` 按最近秩求得。

```bash
python -m zipfile -e macro/results/vllm-six-methods-16-token-2026-12-03/measurements.zip runs/vllm/six-methods-audit
cd runs/vllm/six-methods-audit/source
python -m experiments.vllm_connector_comparison --work .. --include-rr --record-output-mismatches --audit-only
```

在配置好 vLLM-Ascend 环境的服务器上可用同一公开计划复跑。先加载 CANN 环境并将仓库根目录加入 `PYTHONPATH`，使用新工作目录。每次启动前脚本检查服务进程和 NPU。

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_BATCH_INVARIANT=0
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python -m macro.vllm_connector_comparison --work runs/vllm/six-methods \
  --receipt /path/to/plan.json --include-rr --output-tokens 16 --record-output-mismatches
```
