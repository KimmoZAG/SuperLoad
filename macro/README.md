# Macro 测试

Macro 测试通过 vLLM-Ascend 回放百炼 To-C 生产轨迹，测量 KV 回载、预填充和解码的端到端性能。百炼 To-C 对比 SuperLoad、Bidaw、Strata I/O 和 vllm-ascend+lmcache。

| 实验 | 入口与数据 |
| --- | --- |
| Qwen3.5-35B-A3B 双卡 ShareGPT 文本窗口 | [实测、输出差异与复算](results/qwen35-tp2-2026-12-13/README.md) · [建库、回放与读回校验](qwen35.md) |
| 百炼 To-C 轨迹回放 | [四系统结果与复算](results/bailian-to-c-2026-12-10/README.md) · [测量入口](sharegpt_serving.py) · [轨迹处理入口](bailian_serving_plan.py) · [运行协议与指标](protocol.md) |
| 百炼 To-C 的 128-token NZ 对照 | [同配置开关对照、逐请求记录与复算](results/nz-native128-e2e-2026-12-15/README.md) |
| ShareGPT 会话恢复 | [计划生成](sharegpt_resume.py) · [运行协议](protocol.md#sharegpt-高并发会话恢复) |
| 连接器测试 | [KV 文件与测量审计测试](tests/) |

主评测使用原轨迹中连续的 672 条请求，保留时间间隔、会话关系、提示长度和输出长度。

从仓库根目录运行连接器和数据校验测试。

```sh
python -m unittest discover -s macro/tests -v
```
