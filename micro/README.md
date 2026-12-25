# Micro 测试

Micro 测试关注从存储回载 KV 到 NPU HBM 的功能、调度和传输。当前 `contention` 和 `workloads` 对比原生 FIFO、Bidaw、Strata I/O、RR 和 SuperLoad。新回放使用完整 Bidaw、Strata 的缓存控制器与按层分发，以及启用校验页的 SuperLoad。发布表格取自归档的五种方法逐窗口记录。

目录职责、结果目录的必备文件、就地更新规则与统计口径见 [CONVENTIONS.md](CONVENTIONS.md)。「状态」一列说明该实验验证的策略或实现是否仍是当前系统，取代某个结果时必须同步更新它。

| 实验问题 | 入口与数据 | 状态 |
| --- | --- | --- |
| 功能与 HBM 数据完整性 | [当前全量回读入口](contention/protocol.md#五方法对照与全页-hbm-回读) · [功能测试](tests/README.md) | 当前入口 |
| 单通道争用 | [四个到达条件与当前回放](contention/protocol.md) · [五方法实测与复算](contention/five-methods/README.md) | 历史实现（当时的 Disk-HRRN 与 SuperLoad） |
| Bidaw 三机制 | [SSD 排序、双队列和按回答长度淘汰](contention/bidaw.py) | 功能验证 |
| 公开负载五方法对照 | [Tool & Agent 结果](tool-agent/README.md) · [四组负载结果](public-workloads/README.md) · [Tool & Agent 协议](workloads/comparison.md) · [四组负载协议](workloads/public-workloads.md) | 当前主表 |
| 读优先、H2D 优先与校验页 | [消融实验与原始记录](ablations/README.md) | 当前（H2D 优先为负结果） |
| 大回载动态分块 | [递进减半](ablations/progressive-chunks/README.md) · [12 分钟连续窗口](ablations/mooncake-continuous-12m/README.md) | 递进减半已被风险模型选块取代，当前证据是后者 |
| AIV 分段搬运与共享 KV 复用 | [DMA 对照、复用消融与原始记录](ablations/aiv-reuse-bailian-to-c/README.md) | 当前 |
| 原生 NZ 整页与首条带修复 | [回载对照与原始记录](ablations/nz-hybrid/README.md) | 历史口径 |
| 传输微基准 | [DRAM 到 HBM 和 Longhorn 文件回载](transport/README.md) | 支持性数据 |

## 五方法对照结果

`tool-agent/` 与 `public-workloads/` 保存已发布的正式配对实测。

| 结果目录 | 负载 | 内容 |
| --- | --- | --- |
| [tool-agent](tool-agent/README.md) | Mooncake Tool & Agent | 16 对正式请求，三种 I/O/缓冲配置 |
| [public-workloads](public-workloads/README.md) | Mooncake Conversation、百炼 To-B、百炼 To-C、FreeInference | 共 48 对请求，三种 I/O/缓冲配置 |

每个目录含 `README.md`、`summary.json`、`measurements.zip`、`release.json` 和 `provenance.json`。ZIP 与固定 GitHub Release 附件逐字节相同，汇总使用包内五种方法的逐窗口记录离线复算。`release.json` 记录来源、SHA-256 和测量提交；上层既有 Release 清单继续供报告构建使用，两者必须逐键相等。

对照包括原生 FIFO、RR、Bidaw、Strata I/O 和 SuperLoad。JSON 的 `chunk-rr` 对应独立的固定分块轮转基线 RR。测量版本及当前代码的实现差异见各运行协议与 `provenance.json`。这里的百炼 To-C 是 KV 回载微测试；DeepSeek E2E 数据位于 [macro/results](../macro/results/deepseek-v2-lite+bailian-to-c/README.md)。

汇总采用每轮最近秩 P95 后取轮间中位数，不是合并所有轮次后的 P95。

## 离线复算

从仓库根目录运行，无需 NPU。每个结果目录的 `recompute.py` 直接读本目录的 `measurements.zip`，与 `summary.json` 不一致时退出码非零。

```sh
python -m unittest discover -s micro/tests -v          # 76 个用例
python scripts/audit_test_data.py                      # SHA-256、成员数、汇总复算、反向扫描
python -m micro.workloads audit                        # Release 附件与测量协议
python scripts/check_links.py                          # 全部相对链接与 GitHub blob URL

python micro/tool-agent/recompute.py
python micro/public-workloads/recompute.py
python micro/ablations/progressive-chunks/recompute.py
python micro/ablations/mooncake-continuous-12m/recompute.py
python micro/ablations/nz-hybrid/recompute.py
python micro/ablations/aiv-reuse-bailian-to-c/recompute.py
python micro/contention/five-methods/recompute.py
python micro/transport/recompute.py
```

`ablations/read-priority` 与 `ablations/copy-priority` 的逐条测量只在 Release 附件里，复算方式见 [ablations/README.md](ablations/README.md)。

## Bidaw 专项微测试

专项微测试复用与当前五方法对照相同的 Bidaw 主机调度器和设备搬运，逐页核对读取内容。它检查相同等待时间下低回载量请求先读、内存命中请求能绕过正在进行的 SSD 请求，以及只交换两轮的合成回答长度时淘汰对象随之交换。受控的 SSD 等待用于验证完成顺序，输出用于功能验证。

```sh
python -m micro.contention.bidaw --device cpu --corpus-root runs/bidaw --output runs/bidaw/cpu.json
python -m micro.contention.bidaw --device 0 --io direct --corpus-root runs/bidaw --output runs/bidaw/ascend.json
```
