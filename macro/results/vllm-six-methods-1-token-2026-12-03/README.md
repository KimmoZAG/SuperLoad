# vLLM-Ascend 六种回载策略的首 token 对照

在一张 Ascend 910B2 上使用 Qwen2.5-3B-Instruct、同一份 ShareGPT 八条请求的到达计划和同一份本批种子 KV。每条请求生成一个 token。六种方法都使用 Direct I/O 和 378 MiB 主机缓冲，FIFO、Round Robin 和 SuperLoad 按 9 MiB 分块。先按 Bidaw、Strata I/O、Libra、SuperLoad、FIFO、Round Robin 的顺序运行，再按反序运行。每次启动预热一轮、计时三轮。[各方法配置](../../protocol.md#六种回载机制的首-token-对照)

| 方法 | 总体 TTFT P95 (ms) | 低回载量 TTFT P95 (ms) | 高回载量 TTFT P95 (ms) | 请求吞吐 (req/s) | 与完整 prefill 一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FIFO | 1372.69 | 1385.40 | 1365.03 | 5.55 | 48/48 |
| Round Robin | 1469.41 | 547.47 | 1574.70 | 5.33 | 48/48 |
| Bidaw Disk-HRRN | 1705.23 | 791.52 | 2160.96 | 5.00 | 48/48 |
| Strata I/O | 1343.38 | 1343.38 | 1431.24 | 5.59 | 48/48 |
| Libra | 1281.72 | 1286.89 | 1252.75 | 6.21 | 48/48 |
| SuperLoad | 1309.11 | 365.69 | 1350.80 | 5.84 | 48/48 |

TTFT 从客户端提交到收到首个生成 token。各 P95 取六轮合并样本的最近秩。低回载量组为 9–27 MiB，高回载量组为 144–180 MiB。每种方法测 48 条，总计 288 条，首 token 均与完整 prefill 一致。计时请求的命中数和回载字节数均符合计划。12 个预热轮共逐字节回读 6.75 GiB KV。

[原始测量与运行源码](measurements.zip) · [汇总 JSON](summary.json) · [同请求计划的六方法 16-token 实验](../vllm-six-methods-16-token-2026-12-03/README.md)

从仓库根目录离线复算。

```sh
python -m zipfile -e macro/results/vllm-six-methods-1-token-2026-12-03/measurements.zip runs/macro/one-token-audit
python -m macro.vllm_connector_comparison --work runs/macro/one-token-audit --audit-only --record-output-mismatches
```

在配置 CANN 和 vLLM-Ascend 的空闲服务器上，使用测量包中的公开 `plan.json` 复跑。沿用连接器协议中的模型、数据集与进程配置。

```sh
python -m macro.vllm_connector_comparison --work runs/macro/one-token \
  --receipt runs/macro/one-token-audit/plan.json --output-tokens 1 --record-output-mismatches
```
