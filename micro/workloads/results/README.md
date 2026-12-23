# 五个真实负载的五系统结果

| 结果目录 | 负载 | 内容 |
| --- | --- | --- |
| [tool-agent-2026-11-28](tool-agent-2026-11-28/README.md) | Mooncake Tool & Agent | 16 对正式请求，三种 I/O/缓冲配置 |
| [public-workloads-2026-11-29](public-workloads-2026-11-29/README.md) | Mooncake Conversation、百炼 To-B、百炼 To-C、FreeInference | 共 48 对请求，三种 I/O/缓冲配置 |

每个目录含 `README.md`、`summary.json`、`measurements.zip` 和 `release.json`。ZIP 与固定 GitHub Release 附件逐字节相同，汇总使用包内五种方法的逐窗口记录离线复算。`release.json` 记录来源和 SHA-256；上层既有 Release 清单继续供报告构建使用。

对照包括原生 FIFO、RR、Bidaw、Strata I/O 和 SuperLoad。JSON 的 `chunk-rr` 对应独立的固定分块轮转基线 RR。测量版本及当前代码的实现差异见各运行协议。这里的百炼 To-C 是 KV 回载微测试；DeepSeek E2E 数据位于 [macro/results](../../../macro/results/deepseek-v2-lite+bailian-to-c/README.md)。

从仓库根目录离线复算，无需 NPU：

```sh
python -m micro.workloads.summarize_results micro/workloads/results/tool-agent-2026-11-28
python -m micro.workloads.summarize_results micro/workloads/results/public-workloads-2026-11-29
python scripts/audit_test_data.py
```
