# 百炼 To-C 端到端回放

## 端到端测试结果

四个系统在同一张昇腾 910B2 上各运行一轮，使用同一个 `/tmp` overlay 文件系统存放外部 KV 快照。统一使用 DeepSeek-V2-Lite、vLLM-Ascend 0.23.0、BF16 原生 MLA NZ KV、128-token KV 页、6 GiB HBM KV 缓存和最多 32 个并发序列。四组均开启异步调度与设备前缀缓存，使用 `FULL_AND_PIECEWISE` 执行图，分段预填充图覆盖至 8,192 token。

回放百炼 To-C 轨迹中最早的连续 672 条请求，覆盖 538 个会话。前 129 条预热，后 543 条计时。各组的请求到达计划和输入、输出 token 数逐条核对一致，计时窗口内均生成 192,118 个 token。回放根据匿名区块标识重建共享前缀，并将原轨迹的各类请求统一映射为文本 token。 [公开轨迹](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/blob/main/qwen_traceA_blksz_16.jsonl)

| 系统 | 首 token P95（秒） | 生成吞吐（token/s） | 完整响应 P95（秒） | 平均 TTFT（秒） | 平均完整响应延迟（秒） |
| --- | ---: | ---: | ---: | ---: | ---: |
| SuperLoad | **29.85** | **869.62** | **47.15** | **12.87** | **23.70** |
| Bidaw | 39.66 | 826.41 | 57.98 | 16.37 | 28.32 |
| Strata I/O | 43.29 | 812.63 | 62.01 | 18.25 | 30.44 |
| vllm-ascend+lmcache | 47.02 | 793.87 | 65.45 | 19.54 | 32.00 |

四个系统均使用 32 页主机 KV 缓存和独立的 84 页回载暂存预算。SuperLoad 与 vllm-ascend+lmcache 使用同一组种子前缀与热点页位置初始化缓存。Strata I/O 使用 FIFO 请求顺序和 `best_effort` 预取，Bidaw 使用到达时预取和按会话管理的缓存。 [运行协议](../../protocol.md#百炼-to-c-生产轨迹回放)

## 数据与复算

[汇总 JSON](summary.json)记录 2026-12-13 四轮回放的五项指标。[逐请求数据 ZIP](matched-replays.zip)包含四套系统各 129 条预热和 543 条计时请求的记录，包括计划到达时间、实测到达和结束时间、输入与输出 token 数及逐 token 时间戳。P95 取排序后第 `ceil(0.95 × N)` 项。TTFT 从客户端提交请求计至收到首 token，完整响应延迟计至响应结束。两项平均延迟均对 543 条计时请求取算术平均。生成吞吐为从首条计时请求提交到最后一条响应结束的窗口内，每秒生成的 token 数。

在仓库根目录执行以下命令，直接读取已发布 ZIP，逐条核对四轮回放的请求标识、计划到达时间及输入输出长度，再复算五项指标。

```bash
python3 -m macro.bailian_results
```
