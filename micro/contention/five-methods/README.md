# 单通道争用与全量 HBM 回读

从 Ascend 910B2 逐窗口记录复算原生 FIFO、RR、Bidaw、Strata I/O 和 SuperLoad 的结果。两项实验分别复用原队首阻塞计划和正式 Mooncake Tool & Agent 对照计划。这批记录使用当时的 Disk-HRRN 和 SuperLoad。[输入条件与当前回放入口](../protocol.md#五方法对照与全页-hbm-回读)

| 实验 | 配置 | 请求对 | 轮数 | 五方法窗口数 | 核对的 HBM 页数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 队首阻塞 | Buffered I/O · 普通缓冲 | 64 | 3 | 3,840 | 11,400 |
| 队首阻塞 | Direct I/O | 16 | 2 | 640 | 1,840 |
| 全量回读 | Buffered I/O · 普通缓冲 | 2 | 1 | 20 | 820 |
| 全量回读 | Buffered I/O · 锁页缓冲 | 2 | 1 | 20 | 820 |
| 全量回读 | Direct I/O | 2 | 1 | 20 | 820 |

队首阻塞的四种到达条件为低回载量请求单独执行、两项同时释放且低回载量请求先入队、两项同时释放且高回载量请求先入队、高回载量请求早到 25 ms。每个窗口核对回载字节数与各请求的首末 HBM 页。Buffered I/O 分四批，每批 16 对。Direct I/O 单批 16 对。每批只写入该批需要的 KV 页，并保留原计划的逻辑偏移。汇总按原协议合并每轮的请求对，计算就绪延迟的最近秩 P95，再取各轮中位数。

全量回读使用正式对照的最小与最大请求对，覆盖同时到达和高回载量请求早到 25 ms 两种条件。每次回载前清零目标 HBM，完成后逐页比对。

[逐窗口原始测量、设备记录与源码](measurements.zip) · [各方法、配置与到达条件的汇总 JSON](summary.json)

在仓库根目录运行 `python micro/contention/five-methods/recompute.py` 可一步完成解包与两项审计。也可以手工执行：

```sh
python -m zipfile -e micro/contention/five-methods/measurements.zip runs/micro/five-methods-audit
python -m micro.contention.compare audit --work runs/micro/five-methods-audit/contention --published-methods
python -m micro.contention.compare audit --work runs/micro/five-methods-audit/full-hbm --full-readback --published-methods
```

数据存放：in-repo（无 Release，`measurements.zip` 是唯一副本）。测量日期、设备、实现提交与 runner 见 [provenance.json](provenance.json)；离线复算 `python micro/contention/five-methods/recompute.py`。
