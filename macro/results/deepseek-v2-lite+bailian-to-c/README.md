# DeepSeek-V2-Lite 百炼 To-C 端到端回放

## 端到端测试结果

各系统均使用单张昇腾 910B2、DeepSeek-V2-Lite、vLLM-Ascend 0.23.0、BF16 原生 MLA NZ KV 和 128-token 条带，配置 6 GiB HBM KV 缓存和最多 32 个并发序列。四组均开启异步调度与设备前缀缓存，使用 `FULL_AND_PIECEWISE` 执行图，分段预填充图覆盖至 8,192 token。各轮在本机 `/tmp` overlay 文件系统上存放外部 KV 快照。

回放百炼 To-C 轨迹中最早的连续 672 条请求，覆盖 538 个会话。前 129 条预热，后 543 条计时。逐条核对请求标识、计划到达时间和输入输出长度，计时窗口内各组均生成 192,118 个 token。回放根据匿名区块标识重建共享前缀，将原轨迹的各类请求统一映射为文本 token。 [公开轨迹](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/blob/main/qwen_traceA_blksz_16.jsonl)

| 系统 | 首 token P95（秒） | 生成吞吐（token/s） | 完整响应 P95（秒） | 平均 TTFT（秒） | 平均完整响应延迟（秒） |
| --- | ---: | ---: | ---: | ---: | ---: |
| SuperLoad | 26.07 | 890.59 | 43.56 | 10.84 | 21.44 |
| Bidaw | 39.66 | 826.41 | 57.98 | 16.37 | 28.32 |
| Strata I/O | 43.29 | 812.63 | 62.01 | 18.25 | 30.44 |
| vllm-ascend+lmcache | 47.02 | 793.87 | 65.45 | 19.54 | 32.00 |

各系统测量一轮，使用同一回放计划、引擎配置和缓存容量。 [运行协议](../../protocol.md#百炼-to-c-生产轨迹回放)

## 数据与复算

[汇总 JSON](summary.json)记录各轮的设备、代码版本和五项指标。[逐请求数据 ZIP](matched-replays.zip)收录表中四套系统的预热及计时记录，包括计划到达时间、实测到达和结束时间、输入输出 token 数及逐 token 时间戳。

P95 取排序后第 `ceil(0.95 × N)` 项。TTFT 从客户端提交请求计至收到首 token，完整响应延迟计至响应结束。两项平均延迟均对 543 条计时请求取算术平均。生成吞吐为从首条计时请求提交到最后一条响应结束的窗口内，每秒生成的 token 数。

在仓库根目录执行以下命令，逐条核对四轮回放并复算表中的五项指标。

```bash
python3 -m macro.bailian_results
```
