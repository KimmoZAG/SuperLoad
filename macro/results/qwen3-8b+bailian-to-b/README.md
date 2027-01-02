# Qwen3-8B Bailian To-B 端到端回放

## 端到端测试结果

2027 年 1 月 2 日与 1 月 1 日，四套系统在单张昇腾 910B2 上各执行两轮计时回放，使用 Qwen3-8B、vLLM-Ascend 0.23.0、BF16 GQA NZ KV 和 `PIECEWISE` 执行图。各组均启用异步调度和设备前缀缓存，配置 36 GiB HBM KV、64 页主机 KV 池和 64 页 SSD 在途读预算。每个 KV 页含 128 token，单步预算为 12,288 token，最多同时运行 128 条序列，SSD 读取线程池上限为 256。

计时使用 Qwen 百炼 To-B Trace B 公开轨迹中序号 140,861 至 160,236 的 19,374 条连续请求（从 0 开始），原始窗口为 `[5907.929, 6627.929]` 秒（约 12 分钟），剔除 2 条超出 32,768 token 共享上下文的请求（序号 146,633 与 152,409）。129 条预热请求（序号 140,732 至 140,860）沿用原到达间隔。计时阶段使用常规解码，每条最多生成 256 个 token（1,351 条被截断，轨迹原上限 8,192），每轮各组均生成 1,339,320 个 token。[公开轨迹](https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/0b4273a1d8a83935b9d9356e78f95c31f2ac64cf/qwen_traceB_blksz_16.jsonl)

### 原始到达速率（2027 年 1 月 2 日测）

计时请求按轨迹原始到达间隔回放。

| SuperLoad | 734.83 | 914.28 | 743.92 | 9835 | 20.06 / 132 |
| Bidaw | 802.33 | 902.59 | 807.51 | 9827 | 12.38 / 112 |
| Strata I/O | 800.51 | 875.00 | 809.23 | 10106 | 8.23 / 59 |
| LMCache | 943.76 | 797.91 | 955.85 | 10851 | 9.67 / — |

### 到达拉长至 3 倍（2027 年 1 月 1 日测）

计时请求的到达间隔统一拉长至原来的 3 倍，覆盖约 2,159.9 秒；其余设置与上表完全一致。

| SuperLoad | 1.56 | 619.11 | 22.84 | 51 | 20.53 / 129 |
| Bidaw | 1.57 | 619.17 | 21.63 | 52 | 27.95 / 173 |
| Strata I/O | 1.64 | 618.93 | 23.48 | 57 | 0.16 / 1 |
| LMCache | 1.73 | 619.02 | 26.01 | 49 | 18.12 / — |

SuperLoad 使用冻结的设计点 2（2、4、8、16 页选块策略，阻塞预算约 654 ms，epsilon≈0.0548，delta=0.01，256 读线程）。Bidaw 按同一回放计划补测，启用到达预取。Strata I/O 使用 vLLM FIFO 准入和 `best_effort` 预取，另配 32 页在线 SSD。LMCache 启用了 `--allow-idle-prefetch-progress`，L1 淘汰水位为 0.8，KV 加载失败策略为 `fail`。四组的解析引擎配置除系统调度器外完全一致（运行时已校验）。[运行协议](../../protocol.md#各系统参数设置)

## 数据与复算

[原始速率汇总 JSON](summary.json)与[逐请求数据 ZIP](matched-replays.zip)记录 1 月 2 日的原始到达间隔轮；[拉长轮汇总 JSON](paced-summary.json)与[逐请求数据 ZIP](paced-replays.zip)记录 1 月 1 日的 3 倍拉长轮。每个 ZIP 包含四组预热和计时记录、公开回放计划，以及含各系统实际引擎和回载配置的溯源文件。

两轮计时负载由[窗口派生工具](../../bailian_window_transform.py)从母作业输入派生（原速轮 `--arrival-stretch 1 --output-cap 256`，拉长轮 `--arrival-stretch 3 --output-cap 256`）；本目录的归档、汇总与说明页由 [build.py](build.py) 从两个作业目录打包生成，并对每项指标与作业自身的汇总交叉核对。逐请求时延结构对比（分档 TTFT、尾部构成、配对差值、并发与解码压力）使用[时延结构报告工具](../../bailian_latency_report.py)。

TTFT 从客户端提交请求计至收到首 token，完整响应时延计至响应结束。P99 取 19,374 条计时请求排序后的第 19,181 项。生成吞吐从首条计时请求提交计至最后一条响应结束。待首 token 峰值为计时阶段已提交、尚未收到首 token 的最大请求数。SSD 读取仅统计计时阶段：SuperLoad、Bidaw 和 Strata I/O 按逐请求归因汇总；LMCache 按 L2 预取完成块计数的前后差值乘页大小（18,874,368 字节）计算，其中拉长轮的计数文件已随工作目录清理，页数差值（1,031 页）由已发布 SSD 读取字节数精确恢复，加载计数记为 null。

在仓库根目录执行以下命令，核对请求并复算两张表中的指标。

```bash
python3 "macro/results/qwen3-8b+bailian-to-b/recompute.py"
```
