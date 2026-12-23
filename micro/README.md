# Micro 测试

Micro 测试关注从存储回载 KV 到 NPU HBM 的功能、调度和传输。当前 `contention` 和 `workloads` 对比原生 FIFO、Bidaw、Strata I/O、RR 和 SuperLoad。新回放使用完整 Bidaw、Strata 的缓存控制器与按层分发，以及启用校验页的 SuperLoad。发布表格取自归档的五种方法逐窗口记录。

| 实验问题 | 入口与数据 |
| --- | --- |
| 功能与 HBM 数据完整性 | [当前全量回读入口](contention/protocol.md#五方法对照与全页-hbm-回读) · [功能测试](tests/) |
| 单通道争用 | [四个到达条件与当前回放](contention/protocol.md) · [五方法实测与复算](contention/results/six-methods-2026-12-03/README.md) |
| Bidaw 三机制 | [SSD 排序、双队列和按回答长度淘汰](contention/bidaw.py) |
| 公开负载 | [五组负载结果目录](workloads/results/README.md) · [Mooncake Tool & Agent](workloads/comparison.md) · [Mooncake Conversation、百炼 To-B、百炼 To-C、FreeInference](workloads/public-workloads.md) |
| 读优先、H2D 优先与校验页 | [消融实验与原始记录](ablations/README.md) |
| 大回载动态分块 | [真机消融结果](ablations/results/progressive-chunks-2026-12-07/README.md) · [复跑入口](ablations/progressive_chunks.py) |
| AIV 分段搬运与共享 KV 复用 | [DMA 对照、复用消融与原始记录](ablations/results/aiv-reuse-bailian-to-c/README.md) |
| 传输微基准 | [DRAM 到 HBM 和 Longhorn 文件回载](transport/README.md) |

从仓库根目录运行功能测试和五组负载结果复算。复算读取仓库中归档的测量包。

```sh
python -m unittest discover -s micro/tests -v
python -m micro.workloads.summarize_results micro/workloads/results/tool-agent-2026-11-28
python -m micro.workloads.summarize_results micro/workloads/results/public-workloads-2026-11-29
```

## Bidaw 专项微测试

专项微测试复用与当前五方法对照相同的 Bidaw 主机调度器和设备搬运，逐页核对读取内容。它检查相同等待时间下低回载量请求先读、内存命中请求能绕过正在进行的 SSD 请求，以及只交换两轮的合成回答长度时淘汰对象随之交换。受控的 SSD 等待用于验证完成顺序，输出用于功能验证。

```sh
python -m micro.contention.bidaw --device cpu --corpus-root runs/bidaw --output runs/bidaw/cpu.json
python -m micro.contention.bidaw --device 0 --io direct --corpus-root runs/bidaw --output runs/bidaw/ascend.json
```
