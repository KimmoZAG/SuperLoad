# Macro 测试

Macro 测试通过 vLLM-Ascend 回放连续的 ShareGPT 会话，包含实际模型 KV 回载、剩余 prefill 和 decode。六种方法为 FIFO、Round Robin、Bidaw、Strata I/O、Libra 和启用校验页的 SuperLoad。当前 ShareGPT 入口默认运行含双队列、Disk-HRRN 和回答长度感知淘汰的 Bidaw。已发布的 Bidaw Disk-HRRN 数字对应旧版排序对照。当前 Strata I/O 入口使用独立的 Strata 连接器与调度器，历史结果对应 FIFO 和合并读取。

| 实验 | 入口与数据 |
| --- | --- |
| 变长输出的六方法端到端回放 | [正式六方法结果](results/sharegpt-progressive-six-2026-12-06/README.md) · [测量入口](sharegpt_serving.py) · [负载、运行协议与指标](protocol.md) |
| 连接器测试 | [KV 文件与测量审计测试](tests/) |

主评测纳入所运行会话中的全部用户轮次，各请求共用输出上限，并可自然结束。

从仓库根目录运行连接器和数据校验测试。

```sh
python -m unittest discover -s macro/tests -v
```

其他配置的实测记录见 [默认引擎回放](results/sharegpt-natural-2026-12-06/README.md) 和 [解码图回放](results/sharegpt-six-graph-2026-12-06/README.md)。
