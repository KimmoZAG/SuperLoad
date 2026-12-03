# Micro 测试

Micro 测试关注从存储回载 KV 到 NPU HBM 的功能、调度和传输。六种方法为 FIFO、Round Robin、Bidaw、Strata I/O、Libra 和 SuperLoad。历史结果中的 `chunk-rr` 即按块轮转的原 SuperLoad。

| 实验问题 | 入口与数据 |
| --- | --- |
| 功能与 HBM 数据完整性 | [六方法全量回读](contention/results/six-methods-2026-12-03/README.md) · [功能测试](tests/) |
| 单通道争用 | [四个到达条件与复跑命令](contention/protocol.md) · [六方法实测](contention/results/six-methods-2026-12-03/README.md) |
| 公开负载 | [Mooncake Tool & Agent](workloads/comparison.md) · [Mooncake Conversation、百炼 To-B、百炼 To-C、FreeInference](workloads/public-workloads.md) |
| 读优先与 H2D 优先 | [单变量消融、原始记录与六方法参照](ablations/README.md) |
| 传输微基准 | [DRAM 到 HBM 和 Longhorn 文件回载](transport/README.md) |

从仓库根目录运行功能测试和公开负载审计。审计复用固定的 Release 测量包。

```sh
python -m unittest discover -s micro/tests -v
python -m micro.workloads audit
python -m micro.workloads audit-public-workloads
```
