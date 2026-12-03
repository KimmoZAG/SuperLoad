# Macro 测试

Macro 测试通过 vLLM-Ascend 回放 ShareGPT 请求，包含实际模型 KV 回载、剩余 prefill 和 decode。六种方法为 FIFO、Round Robin、Bidaw Disk-HRRN、Strata I/O、Libra 和 SuperLoad。

| 实验 | 入口与数据 |
| --- | --- |
| 每条生成 16 个 token | [六方法结果、原始记录与复算](results/vllm-six-methods-16-token-2026-12-03/README.md) |
| 首 token 专项 | [六方法结果、原始记录与复算](results/vllm-six-methods-1-token-2026-12-03/README.md) · [历史五方法回放](results/vllm-connectors-2026-12-01/README.md) |
| 分块消融 | [FIFO 参照与 SuperLoad 的三种分块设置](results/vllm-variable-2026-11-30/README.md)。同一请求计划下的六方法参照见 16-token 实验。 |
| 连接器测试 | [KV 文件与测量审计测试](tests/) |

批量回放入口默认运行六种方法。用 `--output-tokens 1` 测首 token，用 `--output-tokens 16` 测完整生成。[连接器配置与运行协议](protocol.md) · [同批六方法回放入口](vllm_connector_comparison.py)

从仓库根目录运行连接器和数据校验测试。

```sh
python -m unittest discover -s macro/tests -v
```
