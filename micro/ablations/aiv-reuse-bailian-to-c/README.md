# AIV 分段搬运与共享 KV 复用

两项微测试均在单张昇腾 910B2 上运行，使用 Qwen3-8B 的 BF16 NZ KV 快照和百炼 To-C 公开请求轨迹。每个 KV 页包含 128 个 token，占 18 MiB。每份页由 36 层的 K 和 V 组成，对应 72 个 HBM 写入片段。测试回放从轨迹中选出的 16 对共享 KV 页的请求，保留原始的 1–90 ms 到达间隔。每组回放 6 轮，轮换执行顺序。存储读取使用一个 Direct I/O 读取线程，默认每次最多处理 4 页，DRAM 暂存使用三个可容纳 8 页的缓冲区。 [公开负载说明](../../workloads/public-workloads.md)

## 实验一 · 分段 DMA 与 AIV 的拷贝性能

两组都从锁页 DRAM 把一份 KV 页写到相同的 72 个分散 HBM 地址。逐段异步 DMA 每段提交一次 `aclrtMemcpyAsync`，所有分段提交后等待一次流同步。AIV 由一次 kernel 提交并行搬运各段。逐段异步 DMA 是本条件下实测更快的 DMA 提交方式。统计来自同一对单页请求的六轮回放，每组共 12 次拷贝观测。单次拷贝耗时从提交路径开始，计至流同步完成。

| 对照组 | 单次拷贝 P50（ms） |
| --- | ---: |
| 逐段异步 DMA 直写 | 23.23 |
| AIV 直读映射 DRAM | **1.18** |

在这项分散写入测试中，逐段异步 DMA 的中位耗时是 AIV 的 **19.7 倍**。

## 实验二 · 第三个设计点的复用收益

两组都使用 AIV 直读映射 DRAM，并使用相同的低回载量优先调度。每组包含 96 次请求对回放，共 192 次请求回载。基线组的每个请求独立读存储，再写入自己的 HBM 页。复用组共享暂存中已就绪的相同 KV 页或同一笔在途读取。两个目标都已登记时，AIV 从同一源片段读取一次，再分别写入两个请求的 HBM 页。

| 对照组 | 存储读取量（GiB） | DRAM 源 KV 载荷（GiB） | 单请求 HBM 就绪 P50（ms） | 单请求 HBM 就绪 P95（ms） | 两请求均就绪 P50（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| AIV，不复用 | 16.03 | 16.03 | 195.4 | 332.1 | 320.5 |
| AIV，启用复用 | **8.12** | **8.12** | **148.2** | **181.8** | **160.1** |

启用复用后，存储读取量和 DRAM 源 KV 载荷均降低 **49.3%**，两请求均就绪的中位时间缩短 **50.0%**。两组最终向 HBM 写入相同的 16.03 GiB。DRAM 源 KV 载荷按拷贝记录计算，等于最终 HBM 写入量减去双目标 AIV 合并所省掉的一份源载荷。低回载量请求覆盖同一对样本，六轮的最慢一次分别为 44.7 ms 和 56.2 ms。

## 数据与复算

单请求 HBM 就绪时延从该请求提交到最后一段写入完成。两请求均就绪时延从第一个请求提交到两者的 KV 均已就绪。P50 使用中位数，P95 使用最近秩法。两项实验都止于 KV 在 HBM 就绪。

[原始测量记录](measurements.zip) · [复算汇总](summary.json)

使用 [真机回放脚本](../../workloads/shared_reload.py) 时，传入对应的公开请求回放计划、模型生成的 NZ 快照和已构建的 scatter 库。DMA 对照选择 `--compare-direct-dma`，复用对照选择 `--compare-aiv-reuse`。两项实验均设置 `--pairs 16 --repeats 6`。

在仓库根目录离线复算表格：

```sh
python micro/ablations/aiv-reuse-bailian-to-c/recompute.py
```

数据存放：in-repo（无 Release，`measurements.zip` 是唯一副本）。测量日期、设备、实现提交与 runner 见 [provenance.json](provenance.json)；离线复算 `python micro/ablations/aiv-reuse-bailian-to-c/recompute.py`。
