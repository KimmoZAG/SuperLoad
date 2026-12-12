# 保留的实验数据

整理基线为 GitHub `main` 的 `cf31ccb90d0a20f20abfd16845b5a3606bcd1939`（2026-12-11 核对）。工作区里的 `main`、`origin/main` 和旧 `runs/` 不能代替这个版本的结果清单。机器可读索引为 [test-data.json](test-data.json)。

| 保留类别 | 数据入口 | 证据范围与缺项 |
| --- | --- | --- |
| Motivation：大小回载概率与共现 | [轨迹回放协议](../micro/contention/protocol.md)、[四组轨迹统计](../micro/workloads/public-workloads.md)、两者的固定 Release 清单 | 真实轨迹上的缓存模拟；分组、预热和统计分母遵循各自协议，不能写成线上实测概率。 |
| Motivation：共现对小回载 P95 的影响 | [单通道争用](../micro/contention/results/six-methods-2026-12-03/README.md) | 保留单独执行、同时到达和大回载早到条件的原始记录、计划及 HBM 验证。 |
| Motivation：NZ 两次拷贝的影响 | 远程 `runs/nz-kv-layout-2026-12-04-ab`、`runs/nz-device-scatter-2026-12-05` | 原始机制记录暂留；尚未把其中对应两次拷贝的受控比较整理成独立发布结果。混合修复实验不能替代这项证据。 |
| 微测试：五个真实负载 × 六系统 | [五组负载结果目录](../micro/workloads/results/README.md)、[Tool & Agent 协议](../micro/workloads/comparison.md)、[其余四组协议](../micro/workloads/public-workloads.md) | 保留各自固定 Release、计划、配置、测量、审计及源码版本。历史实现与当前实现的区别遵循原协议。 |
| 三个设计点专项 | [读取/H2D 优先级](../micro/ablations/README.md)、[动态分块](../micro/ablations/results/progressive-chunks-2026-12-07/README.md)、[NZ 混合修复](../micro/ablations/results/nz-hybrid-2026-12-08/README.md) | 保留上述专项证据；它们与最终三个设计点的对应关系应随最终设计定义核对，不能仅凭文件名认定覆盖齐全。 |
| 设计点消融及组合 | 上述专项、远程 `runs/parity-cache-2026-12-05`、`runs/parity-retain-2026-12-05`、`runs/parity-pending-2026-12-06` | 已有局部消融；尚未确认完整的三设计点组合矩阵。 |
| 开销与资源占用 | [传输微基准](../micro/transport/README.md)、专项配置与逐事件记录 | 传输耗时、缓冲容量及冗余存储量可作支撑；尚未确认独立、完整的 CPU、主机内存、NPU 内存占用测量。设备预检不能替代峰值资源测量。 |
| E2E | [DeepSeek-V2-Lite 百炼 To-C](../macro/results/bailian-to-c-2026-12-10/README.md) | 六系统原配置及最强 FIFO 同配置对照全部保留。`vllm-ascend+lmcache` 使用同一批种子前缀和热点 KV，主机分配 32 页常驻池和独立的 84 页暂存池。129 条预热及 543 条计时请求完整执行，计时窗口内成功向 NPU 回载 286 页。`vllm-ascend+mooncake` 保存为缓存写入失败的诊断结果，未纳入外部缓存基线对比表。 |

六个独立系统为 FIFO、RR、Bidaw、Strata I/O、Libra 和 SuperLoad。RR 的历史数据标识仍为 `chunk-rr`，它不是 SuperLoad 未优化版；SuperLoad 消融按所移除的设计点命名。

## 数据保留与核验

保留结果包及其汇总、计划、配置、输入轨迹的固定版本/哈希、测量源码、逐请求或逐窗口记录和正确性证据。共享于多类实验的文件只登记一次，不能因属于旧运行目录就删除。未列入 Git 的 Coder 工作区数据另记在远程 `docs/data-cleanup-2026-12-11.json`，不等同于已发布证据。

已发布 ZIP 保持原样，历史字段和源码不批量改写。整理只更新目录、索引和展示名。删除远程重复副本前，须核对副本与保留包的逐文件哈希、包外依赖和运行状态；只核对目录名不足以支持删除。本清单没有授权删除 GitHub Release 附件。

从仓库根目录进行离线核验：

```sh
python scripts/audit_test_data.py
# 缓存目录按 TAG/ASSET 组织时，额外核对 Release 附件：
python scripts/audit_test_data.py --release-dir /path/to/release-cache
```

脚本验证索引路径、已提交 ZIP 的 SHA-256、CRC 与 JSON 可解析性，以及 DeepSeek 结果包的模型、请求数和六系统覆盖；对两种连接器补测还核对共用配置及请求集合、重新计算指标，并核对 NZ 字节验证记录及缓存诊断计数。LMCache 另核对逐请求完成记录和计时窗口内的成功回载增量。Release 清单只检查格式和固定哈希；附件未下载时，不声称已验证其内容。此命令不连接 NPU，不启动基准。

2026-12-11 已用留存的 Release 缓存核对三份既有清单的附件 SHA-256 和 ZIP CRC，并为 [读取/H2D 优先级原始包](../micro/ablations/priority-results-release.json) 补充固定哈希；四个附件均通过。此检查验证文件完整性，不等同于重新计算全部实验指标。
