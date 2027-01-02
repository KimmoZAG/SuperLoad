# Macro 测试

Macro 测试通过 vLLM-Ascend 回放百炼 To-C、Exgentic v2 和 Mooncake Tool & Agent 轨迹，测量 SuperLoad、Bidaw、Strata I/O 和 LMCache 的端到端性能。

| 实验 | 入口与数据 |
| --- | --- |
| Qwen3.5 长前缀重访间隔 | [百炼全轨迹的离线统计与复算](diagnostics/qwen35-revisit-20261222/README.md) |
| Qwen3.5-35B-A3B 双卡解码诊断 | [候选分数、GDN 算子与逐层复算](qwen35_decode.md) |
| Qwen3.5-35B-A3B 双卡混合调度诊断 | [预填充、回载和 GDN 末态复算](qwen35_mixed.md) |
| Qwen3.5-35B-A3B 双卡 ShareGPT 文本窗口 | [SuperLoad 和 LMCache 端到端结果](results/qwen35-tp2+sharegpt/README.md) · [历史诊断与输出核验](results/qwen35-tp2-2026-12-13/README.md) · [建库、回放与读回校验](qwen35.md) |
| DeepSeek-V2-Lite 百炼 To-C 轨迹回放 | [四系统结果与复算](results/deepseek-v2-lite+bailian-to-c/README.md) · [测量入口](sharegpt_serving.py) · [轨迹处理入口](bailian_serving_plan.py) · [运行协议与指标](protocol.md#百炼-to-c-生产轨迹回放) |
| Qwen3-8B 百炼 To-C 轨迹回放 | [四系统结果与复算](results/qwen3-8b+bailian-to-c/README.md) · [运行协议](qwen3_nz.md) |
| Qwen3-8B Mooncake Tool & Agent 轨迹回放 | [四系统结果与复算](results/qwen3-8b+mooncake-tool-agent/README.md) · [回放入口](mooncake_serving.py) |
| Qwen3-8B 百炼 To-B 轨迹回放 | [四系统结果与复算](results/qwen3-8b+bailian-to-b/README.md) · [窗口派生](bailian_window_transform.py) · [时延结构对比](bailian_latency_report.py) |
| Qwen3-8B 百炼 To-C SSD 读取 worker 对照 | [六档结果与复算](results/qwen3-8B+bailian-to-c+adjust-ssd-worker/README.md) |
| Exgentic v2 智能体轨迹回放 | [四系统结果与复算](results/glm-4.7-flash+exgentic-v2/README.md) · [运行协议](protocol.md#exgentic-v2-智能体轨迹回放) |
| ShareGPT 会话恢复 | [计划生成](sharegpt_resume.py) · [运行协议](historical-protocols.md#sharegpt-高并发会话恢复) |
| Mooncake 诊断性补测 | [运行协议](historical-protocols.md#mooncake-诊断性补测) |
| 连接器测试 | [KV 文件与测量审计测试](tests/) |
| Qwen3.5 容量与累计写入预算 | [准入及淘汰策略离线推算](diagnostics/qwen35-capacity-20261222/README.md) |

从仓库根目录运行连接器和数据校验测试。

```sh
python -m unittest discover -s macro/tests -v
```
