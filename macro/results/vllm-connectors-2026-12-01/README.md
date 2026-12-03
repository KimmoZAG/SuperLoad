# vLLM-Ascend 五种回载机制的首 token 对照

在同一 vLLM-Ascend 连接器中回放八条 ShareGPT 请求，对比 SuperLoad、整请求 FIFO、Bidaw Disk-HRRN、Strata I/O 和 Libra。三种论文机制按单机昇腾回载路径实现。所有方法共用 Qwen2.5-3B-Instruct 生成的 KV 文件、计划到达时刻、Direct I/O、378 MiB 主机缓冲预算和 Ascend 910B2。FIFO 与 SuperLoad 均按 2 页分块，每页 4.5 MiB。[各机制配置](../../protocol.md#六种回载机制的首-token-对照)

每个请求生成一个 token。五种方法分别启动两次，每次预热一轮，再计时三轮。前四种实测机制的启动顺序为 Bidaw、Strata I/O、Libra、SuperLoad，再按逆序重复。两次 FIFO 在这八批之后单独补测。各轮均使用原计划的请求到达顺序。

对于 9–27 MiB 回载请求，SuperLoad 的 P95 首 token 延迟为 0.512 s，FIFO 为 1.437 s，三种论文对照中最快的 Bidaw Disk-HRRN 为 0.709 s。图中该指标取每种方法 30 条记录合并排序后的第 29 条。三个大回载面板分别展示同一个 144、162、180 MiB 请求在六轮中的 TTFT 中位数，足以看出哪条请求变快、哪条变慢。

[原始测量](measurements.zip)包含公开请求清单、种子输出指纹、KV 页清单、引擎版本、十批逐请求计时及连接器完成事件。[汇总数据](summary.json)包含逐请求中位数和分组 P95。全部 240 个计时请求均与完整 prefill 的首 token 一致，实际缓存命中与回载字节数逐请求核对。十个预热轮共从设备读回 5.625 GiB KV，并与种子文件逐字节比对。

从仓库根目录离线复算：

```bash
python -m zipfile -e macro/results/vllm-connectors-2026-12-01/measurements.zip runs/connector-audit
python -m macro.vllm_connector_comparison --work runs/connector-audit --include-fifo --audit-only
```

[16-token 诊断数据](diagnostic-16-token.zip)来自另一组四方法回放。185/192 个完整输出与完整 prefill 一致，Bidaw 的 6 条和 Strata I/O 的 1 条有差异。附带的 Bidaw 诊断在批次无关模式下实测 24 条请求，首 token 全部一致，23 条完整序列一致。

后续将 FIFO、Round Robin、Bidaw、Strata I/O、Libra 和 SuperLoad 放在同一批次重测，每条生成 16 个 token。[六方法端到端实测](../vllm-six-methods-16-token-2026-12-03/README.md) · [六方法首 token 实测](../vllm-six-methods-1-token-2026-12-03/README.md)
