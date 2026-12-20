# Qwen3-8B 百炼 To-C 端到端回放

## 端到端测试结果

2026 年 12 月 20 日在同一张昇腾 910B2（0000:C1:00.0）上，对四个系统各测一轮。Qwen3-8B 使用 vLLM-Ascend 0.23.0、修复后的 BF16 GQA NZ worker 和 128-token KV 块。共同引擎配置为 32 GiB HBM KV、最多 96 个并发序列、12,288 个批次 token、17,408 个上下文 token、异步调度、设备前缀缓存以及 PIECEWISE 执行图。图捕获尺寸为 1、2、4、8、16、32、64、128。各系统保留各自的连接器和调度器。

逐条沿用 DeepSeek-V2-Lite 实验的百炼 To-C 计划。公开 Trace A 最早的连续 672 条请求覆盖 538 个会话，前 129 条预热，后 543 条计时。保留原始到达间隔、输入输出长度和共享前缀关系。每轮计时生成 192,118 个 token。[公开轨迹](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/blob/main/qwen_traceA_blksz_16.jsonl)

| 系统 | 首 token P50（毫秒） | 首 token P95（毫秒） | 生成吞吐（token/s） |
| --- | ---: | ---: | ---: |
| SuperLoad | 627.08 | 5,517.52 | 864.49 |
| Bidaw | 652.40 | 6,374.68 | 867.69 |
| Strata I/O | 636.98 | 7,315.67 | 860.32 |
| LMCache | 695.36 | 7,228.81 | 860.96 |

外部 KV 使用 Coder Longhorn 持久卷上的 Direct I/O。工作区重启后分到另一张 910B2，因此在补测使用的同一张卡上复跑了 LMCache。完成并校验 LMCache 后清理其可重建快照，再按原页索引和几何恢复另外三组的共用快照。三种连接器按原协议在正式预热前附带一条 HBM 读取校验请求，成对回放核对的是随后相同的 129 条预热和 543 条计时请求。

[运行协议](../../qwen3_nz.md)

## 数据与复算

[汇总 JSON](summary.json)记录各轮的实际引擎配置、设备、版本和指标。[逐请求数据 ZIP](matched-replays.zip)收录四组预热及计时记录、公开回放计划、快照页索引、运行日志、设备检查和测量所用 NZ worker。

首 token 延迟从客户端提交计至收到首 token，P50 和 P95 分别取 543 条计时请求的第 272 项和第 516 项。生成吞吐为 192,118 个 token 除以从首条计时请求提交到最后一条响应完成的时长。

在仓库根目录复算表中指标。

```bash
python3 -m macro.bailian_results --model qwen3-8b
```
