# Qwen3-8B Mooncake Tool & Agent 端到端回放

## 端到端测试结果

2026 年 12 月 27 日，在单张昇腾 910B2 上使用 vLLM-Ascend 0.23.0、BF16 GQA NZ KV 和 PIECEWISE 执行图回放 Mooncake FAST’25 Tool & Agent 公开轨迹。两组共用 131,072 token 的上下文上限、36 GiB HBM KV 池、128 token 的 KV 页、128 条并发序列上限及每步 12,288 token 的批量预算。分块预填充按页表直接读取 NZ KV。

保留轨迹窗口 `[3,465,000, 3,507,000)` ms 内 247 条计时请求的原始到达间隔。预热使用窗口前 129 条请求及其原始输出长度。计时阶段采用常规解码，每条请求生成 `min(轨迹输出长度, 256)` 个 token，两组各生成 23,054 个 token。SuperLoad 使用冻结的 2、4、8、16 页动态选块策略、SSD 读取和 H2D 双阶段调度，以及 AIV 辅助的共享回载。[实验设计](../../../overview.md#端到端测试)

| 系统 | 首 token P99（秒） | 生成吞吐（token/s） | 完整响应 P99（秒） |
| --- | ---: | ---: | ---: |
| SuperLoad | 55.60 | 230.80 | 73.73 |
| Bidaw | 76.55 | 231.22 | 77.94 |
| Strata I/O | | | |
| LMCache | | | |

## 数据与复算

[汇总 JSON](summary.json)记录实际引擎配置和测量版本。[逐请求数据 ZIP](matched-replays.zip)收录两组预热及计时记录、公开回放计划、回载配置、冻结策略和测量使用的 NZ worker。正式 [Mooncake 回放入口](../../mooncake_serving.py)用 `--model qwen3-8b --output-cap 256` 选择同一配置。归档中的 `qwen3-8b.json` 可解压至 `--read-chunk-policy-dir` 指定的目录。

TTFT 从客户端提交请求计至收到首 token，完整响应时延计至响应结束。P99 取 247 条计时请求中的第 245 项。生成吞吐用 23,054 个 token 除以首条计时请求实际提交到末条响应完成的时长。

在仓库根目录复算表中指标。

```bash
python3 "macro/results/qwen3-8b+mooncake-tool-agent/recompute.py"
```
