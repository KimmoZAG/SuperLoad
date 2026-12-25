# 传输微基准

在 Ascend 910B2 上逐块串行测量普通 DRAM 到 HBM、CANN 锁页 DRAM 到 HBM，以及 Longhorn ext4 经 Direct I/O 读入普通 DRAM 再拷到 HBM。另测锁页缓冲上的同步拷贝与异步提交后立即等待。队列深度均为 1。[原始样本、设备记录和运行源码](measurements.zip)

单次传输测量直接调用读取和 H2D。当前容器未暴露 NDS 设备或可调用的 NDS 库，文件侧测量对应 Longhorn 经主机暂存的路径。

调度器层面另看正式 Mooncake Tool & Agent 实验的存储到 HBM 双请求吞吐。下表取高回载量请求早到 25 ms 的条件，展示各轮吞吐的中位数，单位为 GiB/s。[逐方法完整测量与协议](../workloads/comparison.md)

| I/O 与缓冲 | FIFO | RR | Bidaw | Strata I/O | SuperLoad |
| --- | ---: | ---: | ---: | ---: | ---: |
| Buffered I/O · 普通 | 0.523 | 0.466 | 0.522 | 0.532 | 2.136 |
| Buffered I/O · 锁页 | 1.331 | 1.442 | 1.324 | 1.388 | 3.491 |
| Direct I/O · 普通 | 0.119 | 0.111 | 0.119 | 0.282 | 0.374 |

```sh
python -m micro.transport.bench --file /path/to/kv.bin --output runs/micro/transport
python -m micro.transport.pinned_copy_modes --file /path/to/kv.bin --output runs/micro/transport-pinned
```

数据存放：in-repo（无 Release，`measurements.zip` 是唯一副本）。测量日期、设备、实现提交与 runner 见 [provenance.json](provenance.json)；离线复算 `python micro/transport/recompute.py`。
