# Qwen3.5-35B-A3B 双卡 ShareGPT 端到端回放

## 端到端测试结果

两种系统均在两张昇腾 910B2 上运行 Qwen3.5-35B-A3B，使用 TP2、BF16、eager 模式、vLLM-Ascend 0.23 和 2,048-token 混合缓存逻辑块。外部快照位于 Longhorn ext4，两种系统均使用 Direct I/O。SuperLoad 使用递进式分块和每卡三个 28 MiB 暂存缓冲区。LMCache 0.5.9 使用 Ascend MP 模式和原生文件系统 L2 后端，配置 4 GiB L1 暂存及 168 MiB 在途读取字节上限，测试配置在写入和预取后释放 L1 缓存对象。 [版本和配置](identity.json)

从 ShareGPT 截取 28 条互异文本窗口，为两种系统分别预建对应的快照。每轮同时提交两个 2,048-token 前缀请求和两个 6,144-token 前缀请求，每条在前缀后追加 64 个原文 token，贪心生成 16 个 token。两种系统各跑一轮计划，排除建库和首批四条预热请求。六个计时批次共 24 条请求。 [公开数据](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/blob/main/ShareGPT_V3_unfiltered_cleaned_split.json) · [ShareGPT 回放协议](../../qwen35.md)

| 系统 | 首 token P95（秒） | 生成吞吐（token/s） | 完整响应 P95（秒） | 平均 TTFT（秒） | 平均完整响应延迟（秒） | 2,048-token TTFT P95（秒） | 6,144-token TTFT P95（秒） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SuperLoad | 1.66 | 13.39 | 4.98 | 1.10 | 4.53 | 1.03 | 1.70 |
| LMCache | 1.99 | 11.80 | 5.47 | 1.52 | 5.11 | 1.99 | 1.79 |

SuperLoad 的两卡事件记录了每条请求的外部回载。LMCache 在建库后清空 vLLM 的本地前缀缓存，回放的预热和计时阶段共命中 114,688 个外部前缀 token，L2 命中 168 个键，本地前缀和 L1 命中计数均为零。这组数据覆盖预建快照的回载场景，缓存容量和暂存结构见各系统的配置。

**输出一致性。** 24 对计时请求的首 token 全部相同，16 token 的完整输出有 18 对相同。
两种前缀长度各有 9/12 对相同。另计的 4 对预热请求中有 3 对完整输出相同。
六个计时批次的生成吞吐均由 SuperLoad 领先。按总输出数和总耗时计算，SuperLoad 吞吐相对
LMCache 高 13.45%，首 token P95 低 16.27%。这里只测了一轮，未测任务准确率。
摘要只能判断输出是否相等，无法从中恢复发生分叉的位置或原因。本组结果仅用于开发诊断。

## 数据与复算

[原始归档提交](https://github.com/KimmoZAG/SuperLoad/commit/dc9521cb0d6aa9334f289961f7448ff2301b94c7)
保留了运行标识、原始测量和汇总。[配对核验](audit.json)记录三个文件的 SHA-256、分组计数和差异记录号。
具体版本和可复核范围见[版本溯源](provenance.md)。

[汇总 JSON](summary.json)保存未四舍五入的指标。[逐请求数据 ZIP](matched-replays.zip)包含两种系统的预热及计时记录，以及 SuperLoad 的双卡回载事件。[运行标识](identity.json)记录模型、数据集、计划、软件版本、缓存配置和 LMCache 命中计数。请求记录保留输入及输出摘要。

TTFT 从客户端提交请求计至收到首个输出 token，完整响应延迟计至响应结束。P95 取排序后第 `ceil(0.95 × N)` 项。两档前缀各有 12 条计时请求。生成吞吐为 384 个输出 token 除以六个计时批次的总耗时。

在仓库根目录执行以下命令，逐条核对两套回放、SuperLoad 的双卡回载量以及归档的 LMCache 命中计数，并复算表中的指标。

```bash
python3 -m macro.qwen35_sharegpt_results
python3 -m macro.qwen35_sharegpt_audit
```
