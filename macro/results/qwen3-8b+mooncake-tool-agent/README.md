# Qwen3-8B Mooncake Tool & Agent 端到端回放

## 端到端测试结果

2026 年 12 月 30 日，四套系统在单张昇腾 910B2 上各执行一轮计时回放，使用 Qwen3-8B、vLLM-Ascend 0.23.0、BF16 GQA NZ KV 和 `PIECEWISE` 执行图。各组均启用异步调度和设备前缀缓存，配置 36 GiB HBM KV、64 页主机 KV 池和 64 页 SSD 在途读预算。每个 KV 页含 128 token，单步预算为 12,288 token，最多同时运行 128 条序列，SSD 读取线程池上限为 256。

计时使用 Mooncake FAST’25 Tool & Agent 公开轨迹中序号 23,039 至 23,438 的连续 400 条请求（从 0 开始）。原始窗口为 `[3,459,000, 3,516,000)` ms，计时请求的到达间隔统一拉长至原来的 3 倍，覆盖约 171 秒。129 条预热请求沿用原到达间隔和输出长度。计时阶段使用常规解码，每条最多生成 256 个 token，各组均生成 40,115 个 token。[公开轨迹](https://github.com/kvcache-ai/Mooncake/blob/main/FAST25-release/traces/toolagent_trace.jsonl)

| 系统 | 首 token P99（秒） | 生成吞吐（token/s） | 完整响应 P99（秒） | 待首 token 峰值 | SSD 读取（GiB / 请求数） |
| --- | ---: | ---: | ---: | ---: | ---: |
| SuperLoad | 36.07 | 202.08 | 68.89 | 73 | 5.94 / 13 |
| Bidaw | 47.92 | 199.92 | 70.23 | 78 | 10.05 / 23 |
| Strata I/O | 54.81 | 182.01 | 86.38 | 115 | 0.21 / 2 |
| LMCache | 43.64 | 184.36 | 81.16 | 91 | 0.00 / 0 |

SuperLoad 使用冻结的 2、4、8、16 页选块策略。Bidaw 按同一回放计划补测，启用到达预取。Strata I/O 使用 vLLM FIFO 准入和 `best_effort` 预取。LMCache 启用了 `--allow-idle-prefetch-progress`，L1 淘汰水位为 0.8。[运行协议](../../protocol.md#各系统参数设置)

## 数据与复算

[汇总 JSON](paced-summary.json)记录表中指标。[逐请求数据 ZIP](paced-replays.zip)包含四组预热和计时记录、公开回放计划及各系统的实际引擎和回载配置。2026 年 12 月 27 日、原始到达间隔下的 247 条请求对照保留在[历史汇总](summary.json)和[历史归档](matched-replays.zip)。

TTFT 从客户端提交请求计至收到首 token，完整响应时延计至响应结束。P99 取 400 条计时请求排序后的第 396 项。生成吞吐从首条计时请求提交计至最后一条响应结束。待首 token 峰值为计时阶段已提交、尚未收到首 token 的最大请求数。SSD 读取仅统计计时阶段，SuperLoad、Bidaw 和 Strata I/O 按逐请求归因汇总，LMCache 按 L2 完成计数的前后差值计算。

在仓库根目录执行以下命令，核对请求并复算表中指标。

```bash
python3 "macro/results/qwen3-8b+mooncake-tool-agent/recompute.py"
```
