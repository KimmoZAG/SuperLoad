# 百炼 To-C 端到端回放

实验使用单张昇腾 910B2、DeepSeek-V2-Lite、vLLM-Ascend 0.23.0 和 BF16 原生 MLA NZ KV。回放百炼 To-C 轨迹中最早的连续 672 条请求，覆盖 538 个会话。前 129 条预热，后 543 条计时，每组计时请求共生成 192,118 个 token。公开轨迹只提供匿名区块标识、长度和时间。回放重建共享前缀与请求长度，通过文本模型执行原轨迹中的所有请求类型。 [公开轨迹](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/blob/main/qwen_traceA_blksz_16.jsonl)

## 六系统原配置

五个基线使用同步调度和解码图。SuperLoad 使用同一套解码图，并开启四请求异步组批和 KV 回载完成通知。Libra 使用默认的 100 ms 相邻 token 间隔目标。

| 系统 | 首 token P95（秒） | 生成吞吐（token/s） | 完整响应 P95（秒） |
| --- | ---: | ---: | ---: |
| 优化后 SuperLoad | **32.78** | **856.87** | **50.06** |
| FIFO | 101.17 | 641.26 | 122.10 |
| RR | 106.21 | 627.74 | 126.54 |
| Strata I/O | 316.65 | 378.14 | 339.05 |
| Libra | 2,343.27 | 73.41 | 2,367.81 |
| Bidaw | 108.55 | 622.94 | 128.72 |

相对这组最强基线 FIFO，SuperLoad 首 token P95 降低 67.6%，吞吐提高 33.6%，完整响应 P95 降低 59.0%。

## 与最强 FIFO 的同配置对照

两边都使用异步调度和相同的执行图，分段预填充图覆盖至 8,192 token。

| 系统 | 首 token P95（秒） | 生成吞吐（token/s） | 完整响应 P95（秒） |
| --- | ---: | ---: | ---: |
| 优化后 SuperLoad | **28.02** | **881.71** | **45.22** |
| FIFO | 40.15 | 826.07 | 58.62 |
| SuperLoad 改善 | 降低 **30.2%** | 提高 **6.7%** | 降低 **22.9%** |

以最强 FIFO 为准，首 token P95 达到降低 30% 的目标，吞吐提升低于 30%。本次计时请求没有触发条带修复。预热 HBM 回读通过，双方 514/543 条计时请求的首 token 一致，6/543 条的完整输出一致。

## 数据与复算

[汇总 JSON](summary.json)记录六系统结果和六组异步对照。 [原始记录 ZIP](measurements.zip)包含逐请求结果、连接器事件、设备启动检查、公开回放计划和 KV 快照元数据。 [运行协议](../../protocol.md#百炼-to-c-生产轨迹回放)

```bash
python3 -m macro.sharegpt_serving audit --archive macro/results/bailian-to-c-2026-12-10/measurements.zip
```
