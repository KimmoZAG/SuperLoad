# 实测证据

## 0.4.0 主机缓存与并发读盘

2026-12-13，Qwen3.5-35B-A3B，双 910B2，TP2，BF16，eager，Longhorn ext4。每档两趟，每趟预热 4 条、计时 24 条。下表按生成 token 总数除以计时总秒数，首 token P95 在同档全部 48 个观测上取最近秩。每趟清空 vLLM 本地前缀缓存。

| 配置 | 四并发 token/s | 四并发首 token P95（ms） | 八并发 token/s | 八并发首 token P95（ms） |
| --- | ---: | ---: | ---: | ---: |
| 0.3.0 单路 Direct I/O | 13.11 | 1,692 | 21.65 | 2,588 |
| 0.4.0 三路 Direct I/O | 13.28 | 1,545 | 22.11 | 2,517 |
| 三路读取，主机全命中 | 14.97 | 889 | 29.01 | 1,011 |
| 主机全命中，50 ms 窗口 | 15.93 | 669 | 25.61 | 5,321 |

每个 rank 的主机缓存上限为 2 GiB，足够容纳本次 1,988 MiB 的整个分片。首次填充单列，未计入热命中数据。三路读盘在两档并发下均缩短 6,144-token 组的等待，但 2,048-token 组的 P95 上升约 11%。窗口组保留首次八并发计时批次的明显停顿。默认配置不打开这些优化。

单独核验的冷读、热读和串行恢复共 168 个分片逐字节一致，串行输出一致 28/28。八并发主机全命中的两次回放之间一致 24/24，与并发完整预填充一致 28/48。加盐完整预填充自身在八并发和串行下也只有 15/24 一致。未完成任务准确率验证。在使用前请检查实际前缀覆盖率和并发输出。

[设置及回滚](qwen35-tp2.md) · [逐请求复算与首 token 诊断](https://github.com/KimmoZAG/SuperLoad/tree/ea41c17fa19647ac35d48d142cae20c76a3133d7/macro/results/qwen35-read-cache-2026-12-13)

## Qwen3.5-35B-A3B 双卡诊断

2026-12-13，2 × 910B2，TP2、BF16、eager、纯文本，Longhorn ext4。每次启动 1 轮预热和 6 轮计时，每轮并发 4 条，分别复用 2,048 和 6,144 个 token，再输入 64 个 token 并贪心生成 16 个 token。Direct I/O 两次启动交换执行顺序，按总 token 数除以总时间合并。首次配对使用开发中的插件，反向配对使用同一 0.3.0 wheel。

| 路径 | 生成吞吐（token/s） | 首 token P95（ms） |
| --- | ---: | ---: |
| 原生完整预填充 | 13.77 | 1,297.69 |
| 原生显存命中 | 15.89 | 694.33 |
| Direct I/O，固定两页 FIFO | 11.15 | 4,280.32 |
| Direct I/O，SuperLoad | 12.41 | 2,139.21 |
| Buffered I/O，SuperLoad，文件已预热 | 14.86 | 806.04 |

Direct I/O 的 2,048-token 前缀首 token P95 从 4,859.53 变为 944.74 ms。该配置整体吞吐低于完整预填充。文件已预热的 Buffered I/O 依赖主机页缓存，不含预热时间，不能作为冷读收益。

研究仓独立串行核验 28 条，56 个分片有效载荷逐字节读回一致，28 条输出均与完整预填充一致。并发 Direct I/O SuperLoad 与原生完整预填充只有 34/48 条全序列一致，原生显存命中也只有 21/24 条全序列一致。此处记录性能诊断，不能证明并发输出等价或正式任务质量。

[双卡配置、回滚与限制](qwen35-tp2.md) · [逐请求证据及复算](https://github.com/KimmoZAG/SuperLoad/tree/c97678f92bcd7af6768960e20eaa5079594b19d2/macro/results/qwen35-tp2-2026-12-13)

## 历史单卡实测

2026 年 11 月 30 日的四配置对照以单张昇腾 910B2 运行 Qwen2.5-3B-Instruct（BF16）。原实验使用 vLLM 0.23.0 和 vLLM-Ascend，启用 eager 模式，通过 Direct I/O 读取 Longhorn ext4。每轮续接 8 条 ShareGPT 会话，各生成 16 个 token，合计回载 576 MiB。四种配置使用同一请求计划及 378 MiB 主机缓冲预算，每配置计时六轮。

| 配置 | 低回载量首 token P95 | 高回载量首 token P95 | 生成吞吐 |
| --- | ---: | ---: | ---: |
| FIFO，固定 2 页 | 1,678.01 ms | 1,610.94 ms | 44.43 token/s |
| SuperLoad，固定 2 页 | 563.46 ms | 1,604.67 ms | 47.23 token/s |
| SuperLoad，固定 8 页 | 585.20 ms | 1,379.53 ms | 52.07 token/s |
| SuperLoad，变块 2/8/28 页 | 523.45 ms | 1,609.10 ms | 49.59 token/s |

低回载量组为 9–27 MiB，高回载量组为 144–180 MiB。192 个计时请求的输出 token 序列与完整 prefill 一致。相比固定 8 页，变块配置的低回载量首 token P95 降低 10.6%，高回载量首 token P95 增加 16.6%，生成吞吐下降 4.8%。

上述数据来自研究仓库的 `eeecf7c9986e539863f931826b26d64b5b4b603a`，测量使用显式 vLLM KV 连接器入口。原报告提供逐轮结果、测量附件、复算与复跑命令。附件 SHA-256 为 `875c17fe5f9c710521de96f675059577bac8527dd1f14c8b490eba1206ece96a`。 [四配置实测报告与原件](https://github.com/KimmoZAG/SuperLoad/tree/eeecf7c9986e539863f931826b26d64b5b4b603a/report/results/vllm-variable-2026-11-30)

前一批 FIFO 与 SuperLoad 对照公布了 vLLM `0fc695f`、vLLM-Ascend `5cb98caaa`、CANN 9.1.0 及封存原件。 [初始固定块对照](https://github.com/KimmoZAG/SuperLoad/releases/tag/results-vllm-ascend-910b2-2026-11-29)
