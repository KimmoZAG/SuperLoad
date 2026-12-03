# 仓库结构

仓库根目录有两个实验入口。[Macro](../macro/README.md) 包含 vLLM-Ascend 的端到端回放、连接器校验和分块消融。[Micro](../micro/README.md) 包含功能与 HBM 校验、单通道争用、公开负载、调度消融和传输微基准。

| 用途 | 位置 |
| --- | --- |
| 研究叙事和实验协议 | [overview.md](../overview.md)、[六种方法对照](../micro/workloads/comparison.md)、[单通道问题验证](../micro/contention/protocol.md) |
| 轨迹回放和 KV 语料 | [superload/dataset/prefix.py](../superload/dataset/prefix.py)、[superload/dataset/corpus.py](../superload/dataset/corpus.py) |
| 六方法基准流水线 | [命令行入口](../superload/cli.py)、[对照执行](../superload/benchmark/comparison.py)、[优化后 SuperLoad 流水线](../superload/schemes/superload.py) |
| 可安装回载库调度器 | [`ReloadScheduler`](../superload/runtime.py)、[运行示例](../superload/demo.py)、[库使用说明](library.md) |
| vLLM-Ascend 连接器与推理对照 | [`SuperLoadConnector`](../superload/integrations/vllm_ascend.py)、[对照入口](../macro/vllm_ascend.py)、[接入说明](../macro/protocol.md) |
| Tool & Agent 正式样本与真机复跑 | [样本重建](../micro/workloads/cohort.py)、[复跑、HBM 校验与审计](../micro/workloads/reproduction.md) |
| 四组公开负载的重建与审计 | [重建命令](../micro/workloads/public-workloads.md#从固定轨迹重建已发布的计划)、[固定轨迹与 SHA-256](../micro/workloads/public-workloads-sources.json)、[原始运行证据与审计](../micro/workloads/public-workloads.md#原始运行证据与结果审计) |
| 基准对照方法与通用 I/O | [Bidaw 排序](../superload/schemes/bidaw.py)、[Libra 流水](../superload/schemes/libra.py)、[文件读与 H2D](../superload/schemes/local.py) |
| AscendCL 与主机缓冲 | [superload/hardware/device.py](../superload/hardware/device.py) |
| 校验、汇总与出图 | [micro/workloads/comparison_data.py](../micro/workloads/comparison_data.py)、[report/comparison.py](../report/comparison.py)、[report/build.py](../report/build.py)、[report/static/](../report/static/) |
| 发布数据与 Pages | [问题验证清单](../micro/contention/prefix-results-release.json)、[Tool & Agent 对照清单](../micro/workloads/comparison-results-release.json)、[四组公开负载对照清单](../micro/workloads/public-workloads-results-release.json)、[vLLM 首 token 测量](../macro/results/vllm-six-methods-1-token-2026-12-03/README.md)、[vLLM 分块测量](../macro/results/vllm-variable-2026-11-30/README.md)、[Pages 工作流](../.github/workflows/pages.yml) |
| 单元测试 | [Macro](../macro/tests/)、[Micro](../micro/tests/) |

六方法对照由基准流水线运行。可安装库提供请求提交和 HBM 就绪通知，vLLM-Ascend 连接器调用库调度器并向推理引擎报告就绪状态。

`data/` 存放轨迹和 KV 语料，`runs/` 存放回放计划、日志与原始测量，`build/` 存放本地 Release 缓存和生成的网页。三类目录均由任务生成，以 GitHub Release 作为公开原始数据入口。 [构建与发布](../README.md#构建与发布)
