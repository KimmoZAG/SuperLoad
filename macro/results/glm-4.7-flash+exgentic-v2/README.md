# GLM-4.7-Flash Exgentic v2 端到端回放

## 端到端测试结果

各系统均在同一张昇腾 910B2 上运行 GLM-4.7-Flash，使用 vLLM-Ascend 0.23.0、BF16 原生 MLA NZ KV 和 128-token 条带。各组配置 1 GiB HBM KV 池、最多 16 个并发序列、1,024 个预填充 token 的预算和 256 个 SSD 读取 worker。各组均开启异步调度，使用相同的 `FULL_AND_PIECEWISE` 执行图捕获大小。每轮预热后清空设备前缀缓存，外部 KV 快照存放在本机 `/tmp` overlay 文件系统。

回放采用 NVIDIA AIPerf 0.15.0 的 Exgentic 请求解码器和固定时间表。按数据分片顺序选取 `tau2_telecom` 下 `tool_calling` 的前八个合格会话，保留各会话初始 90 秒内满足 8,192-token 上下文限制的原始调用，每个会话至少五条。输入由 GLM-4.7-Flash 的 tokenizer 和聊天模板编码，保留原始消息、工具定义、会话内到达间隔及记录的输出 token 数。首批 8 条请求用于预热，后续 61 条计时，各轮均生成 7,769 个 token。 [AIPerf 回放协议](https://docs.nvidia.com/aiperf/v0.15.0/reference/benchmark-datasets#exgentic-agent-trace-replay) · [固定版本数据分片](https://huggingface.co/datasets/Exgentic/agent-llm-traces-v2/blob/4b8ad4ab198438e5a170f9171c19c6a2cf7c1814/data/train/0008.parquet)

| 系统 | 轮次 | 首 token P95（秒） | 生成吞吐（token/s） | 完整响应 P95（秒） | 平均 TTFT（秒） | 平均完整响应延迟（秒） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperLoad | 2 | 16.75 | 329.46 | 21.80 | 7.81 | 12.68 |
| Bidaw | 1 | 18.82 | 313.11 | 22.58 | 9.20 | 14.01 |
| Strata I/O | 1 | 19.76 | 294.42 | 24.20 | 9.22 | 14.66 |
| vLLM-Ascend + LMCache | 2 | 25.85 | 228.81 | 31.38 | 16.28 | 22.07 |

六轮均在 2026-12-19 UTC 完成。SuperLoad 两轮使用常规异步调度及提前回载完成通知，实测源码为 `41dacd0` 加归档中的调度差异，对应 `80f67da` 的调度路径。每项先按单轮计算，再对同一系统的各轮取算术平均。

## 数据与复算

[汇总 JSON](summary.json)记录各轮的起止时间、设备、实现版本和五项指标。[逐请求数据 ZIP](matched-replays.zip)收录六轮的预热和计时记录、公开回放计划、采样记录及配置核验材料。请求记录包含计划到达时间、实际到达和结束时间、输入输出 token 数及逐 token 时间戳。

P95 取排序后第 `ceil(0.95 × N)` 项。TTFT 从客户端提交请求计至收到首 token，完整响应延迟计至响应结束。两项平均延迟均对每轮的 61 条计时请求取算术平均。生成吞吐为从首条计时请求提交到最后一条响应结束的窗口内，每秒生成的 token 数。

在仓库根目录执行以下命令，逐轮核对请求和引擎配置，并复算表中的五项指标。

```bash
python3 -m macro.exgentic_results
```
