# 百炼 To-C 端到端回放

实验使用单张昇腾 910B2、DeepSeek-V2-Lite、vLLM-Ascend 0.23.0 和 BF16 原生 MLA NZ KV。回放百炼 To-C 轨迹中最早的连续 672 条请求，覆盖 538 个会话。前 129 条预热，后 543 条计时，每组计时请求共生成 192,118 个 token。公开轨迹只提供匿名区块标识、长度和时间。回放重建共享前缀与请求长度，通过文本模型执行原轨迹中的所有请求类型。 [公开轨迹](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/blob/main/qwen_traceA_blksz_16.jsonl)

## 六系统原配置

五个基线使用同步调度和解码图。SuperLoad 使用同一套解码图，并开启四请求异步组批和 KV 回载完成通知。Libra 使用默认的 100 ms 相邻 token 间隔目标。

| 系统 | 首 token P95（秒） | 生成吞吐（token/s） | 完整响应 P95（秒） |
| --- | ---: | ---: | ---: |
| 优化后 SuperLoad | **32.78** | **856.87** | **50.06** |
| FIFO | 101.17 | 641.26 | 122.10 |
| RR | 106.21 | 627.74 | 126.54 |
| Strata I/O | 316.65 | 378.14 | 339.05 |
| Libra | 2,343.27 | 73.41 | 2,367.81 |
| Bidaw | 108.55 | 622.94 | 128.72 |

相对这组最强基线 FIFO，SuperLoad 首 token P95 降低 67.6%，吞吐提高 33.6%，完整响应 P95 降低 59.0%。

## 与最强 FIFO 的同配置对照

SuperLoad、FIFO 和补测的 `vllm-ascend+lmcache` 都使用异步调度和相同的执行图，分段预填充图覆盖至 8,192 token。LMCache 的连接器配置及回载重算记录见下文。

| 系统 | 首 token P95（秒） | 生成吞吐（token/s） | 完整响应 P95（秒） |
| --- | ---: | ---: | ---: |
| 优化后 SuperLoad | **28.02** | **881.71** | **45.22** |
| FIFO | 40.15 | 826.07 | 58.62 |
| vllm-ascend+lmcache | 46.54 | 796.31 | 67.08 |
| SuperLoad 相对 FIFO 改善 | 降低 **30.2%** | 提高 **6.7%** | 降低 **22.9%** |

以最强 FIFO 为准，首 token P95 达到降低 30% 的目标，吞吐提升低于 30%。本次计时请求没有触发条带修复。预热 HBM 回读通过，双方 514/543 条计时请求的首 token 一致，6/543 条的完整输出一致。

## vllm-ascend+lmcache 补测

2026-12-12 至 13 日使用标准 `AsyncScheduler` 和 LMCache 官方 `LMCacheMPConnector` 完成补测。模型、BF16、MLA NZ、128-token 页、6 GiB HBM KV、32 并发、17,408-token 上下文和批次 token 上限、设备前缀缓存及执行图均与上述 SuperLoad 对齐。129 条预热及 543 条计时请求全部完成，计时输出共 192,118 token；逐请求到达时间、输入输出长度及完成记录通过离线核对。使用固定 [LMCache 源码 d43458e](https://github.com/LMCache/LMCache/tree/d43458ed6cb27a3387ad042ff32b83756c7f1662) 的 NPU 核心，原 vLLM/vLLM-Ascend 源码没有修改。

功能验证关闭设备前缀缓存，重复请求从 LMCache 命中 768 token；6 页原生 NZ KV 共 23,887,872 字节在保存前与回载后逐字节一致。首 token 一致，8-token 完整输出不一致。正式 E2E 未安装字节观察器；与 SuperLoad 的 543 条计时输出相比，303 条首 token 一致，完整输出均不一致。这是匿名轨迹定长回放，不构成生成质量评测。

计时窗口内成功向 NPU 回载 116 个 chunk，L2 后端成功读取 202 个 chunk，均为累计次数而非去重页数。采用 LMCache 默认非阻塞查询、5 秒读锁租约和 vLLM 官方 `kv_load_failure_policy=recompute`。日志记录 18 次回载失败重算事件，累计 19 次请求重排、6,912 token 受影响；所有请求最终仍生成规定长度的输出，表中指标包括等待和重算开销。相对这组 LMCache 结果，SuperLoad 首 token P95 降低 39.8%，吞吐提高 10.7%，完整响应 P95 降低 32.6%。

LMCache 的 L1 载荷容量配置为 121.5 MiB，并共用 L1 做缓存及读取暂存；L2 使用 Direct I/O，读取在途字节上限为 318.9375 MiB，载荷容量上限与 SuperLoad 原快照大小一致，为 5,804,752,896 字节。它按自身规则在线写回和淘汰，未预装 SuperLoad 的快照及热点页。这组对照衡量这些配置下的完整系统表现，不能单独归因于回载调度。 [具体配置与复现命令](../../protocol.md#vllm-ascendlmcache-补充基线)

## vllm-ascend+mooncake 诊断性补测

2026-12-12 使用标准 `AsyncScheduler` 和 `AscendStoreConnector`、Mooncake 后端、`kv_both` 角色及异步回载完成两轮完整回放。第二轮首 token P95 为 44.34 秒、生成吞吐为 807.90 token/s、完整响应 P95 为 63.13 秒。共同推理参数与上述 SuperLoad 对齐，两轮都完成 129 条预热和 543 条计时请求；这组只保留为诊断记录。

独立功能验证关闭设备前缀缓存，第二次请求从 Mooncake 命中 768 token。保存与回载的 6 个完整 NZ KV 页共 23,887,872 字节逐字节一致；首 token 一致，8-token 完整输出不一致。正式 E2E 没有安装字节观察器。第二轮与 SuperLoad 的计时输出中，303/543 条首 token 一致，1/543 条完整输出一致；这些数字只说明一致性范围，不构成生成质量评测。

**完整轨迹中的外部缓存未有效工作。** 在相同的 32 页主机 KV 载荷池（121.5 MiB）和 84 页暂存预算（318.9375 MiB）下，两轮日志均记录 483 次批写失败，错误为容量不足。第二轮共报告 6,751 次失败 key 写入尝试，未观察到正回载量请求，结束时 offload 目录文件字节数为 0。降低淘汰水位、启用淘汰时落盘及缩短失败分配超时后，问题仍存在。以上 Mooncake 数值反映这一预算下包含缓存写入失败及计算回退的系统性能，未纳入上面的外部缓存基线对比表。

两种连接器的 offload 路径均位于 Longhorn 挂载的 ext4 文件系统，本次没有验证其物理 SSD/NVMe 位置；内部缓冲、元数据和进程总 RSS 不能由上述载荷预算直接推出。两项补测使用 NPU 5（`41:00.0`），历史结果使用 NPU 2（`C2:00.0`），均为单张 64 GiB 昇腾 910B2；本次未在补测卡上重跑 SuperLoad。当前还缺少完整轨迹中有效使用 Mooncake 外部缓存的同预算结果。

## 数据与复算

[汇总 JSON](summary.json)记录六系统结果、六组异步对照及两种连接器的补测。既有[原始记录 ZIP](measurements.zip)保持不变；新增 [LMCache 原始记录 ZIP](lmcache.zip)包含完整回放、功能验证、监控快照、逐请求完成记录和未完成运行的诊断证据；[Mooncake 原始记录 ZIP](mooncake.zip)保存两轮结果及缓存失败日志。两包均包含实际配置、设备检查、框架源码版本及执行脚本。复算命令同时读取同目录的三个 ZIP。 [运行协议](../../protocol.md#百炼-to-c-生产轨迹回放)

```bash
python3 -m macro.sharegpt_serving audit --archive macro/results/bailian-to-c-2026-12-10/measurements.zip
```
