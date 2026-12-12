# Micro 测试

Micro 测试关注从存储回载 KV 到 NPU HBM 的功能、调度和传输。当前 `contention` 和 `workloads` 的对照包含原生 FIFO、完整机制的 Bidaw、Strata I/O、Libra、独立的 Round Robin 基线，以及启用校验页的 SuperLoad。当前 Strata I/O 入口使用 Strata 的缓存控制器、组批和按层分发。已发布的六方法结果使用当时的版本和方法标识。

| 实验问题 | 入口与数据 |
| --- | --- |
| 功能与 HBM 数据完整性 | [当前全量回读入口](contention/protocol.md#六方法对照与全页-hbm-回读) · [功能测试](tests/) |
| 单通道争用 | [四个到达条件与当前回放](contention/protocol.md) · [历史六方法实测](contention/results/six-methods-2026-12-03/README.md) |
| Bidaw 三机制 | [SSD 排序、双队列和按回答长度淘汰](contention/bidaw.py) |
| Libra 混合组批 | [单 NPU 受控批次验证](contention/libra.py) |
| 公开负载 | [五组负载结果目录](workloads/results/README.md) · [Mooncake Tool & Agent](workloads/comparison.md) · [Mooncake Conversation、百炼 To-B、百炼 To-C、FreeInference](workloads/public-workloads.md) |
| 读优先、H2D 优先与校验页 | [消融实验与原始记录](ablations/README.md) |
| 大回载动态分块 | [真机消融结果](ablations/results/progressive-chunks-2026-12-07/README.md) · [复跑入口](ablations/progressive_chunks.py) |
| 传输微基准 | [DRAM 到 HBM 和 Longhorn 文件回载](transport/README.md) |

从仓库根目录运行功能测试和公开负载审计。审计复用固定的 Release 测量包。

```sh
python -m unittest discover -s micro/tests -v
python -m micro.workloads audit
python -m micro.workloads audit-public-workloads
```

## Libra 混合组批微测试

存储回放的 `libra` 复用 Macro 的 FIFO 双缓冲回载调度器，以合成 KV 文件测量 I/O 和 HBM 就绪。混合组批测试在第一条请求开始解码后提交一条需要预填充的请求，使用 Macro 的同一模型调度器，校验确有混合批次且其 prefill token 数符合当轮预算。

```sh
python -m micro.contention.libra --output runs/libra/mixed-batches.json
```

## Bidaw 专项微测试

专项微测试复用与当前六方法对照相同的 Bidaw 主机调度器和设备搬运，逐页核对读取内容。它检查相同等待时间下低回载量请求先读、内存命中请求能绕过正在进行的 SSD 请求，以及只交换两轮的合成回答长度时淘汰对象随之交换。受控的 SSD 等待用于验证完成顺序，输出用于功能验证。

```sh
python -m micro.contention.bidaw --device cpu --corpus-root runs/bidaw --output runs/bidaw/cpu.json
python -m micro.contention.bidaw --device 0 --io direct --corpus-root runs/bidaw --output runs/bidaw/ascend.json
```
