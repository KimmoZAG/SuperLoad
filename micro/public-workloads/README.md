# 四组公开负载的五系统回载结果

本目录保留 2026-11-29 发布的 Mooncake Conversation（16 对）、百炼 To-B（11 对）、百炼 To-C（16 对）和 FreeInference（5 对）实测。设备批次、统计分母、样本限制、HBM 抽样验证范围及源码证据限制见 [实验说明](../workloads/public-workloads.md)。

- [summary.json](summary.json)：`workloads` 下分别为 `mooncake-conversation`、`qwen-to-b`、`qwen-to-c`、`freeinference`，每组包含三种 I/O/缓冲配置、两个到达间隔及五系统的逐轮和中位数统计。时延为毫秒，吞吐为 GiB/s。
- [measurements.zip](measurements.zip)：四组计划和原始测量，以及 FreeInference 在 2 GiB 高回载上限筛选前的完整计划。
- [release.json](release.json)：[原始 Release](https://github.com/KimmoZAG/SuperLoad/releases/tag/results-public-workloads-910b2-2026-11-29) 的附件标识与 SHA-256。

汇总采用每轮最近秩 P95 后取轮间中位数，不是合并所有轮次后的 P95。输入轨迹固定地址与哈希见 [来源清单](../workloads/public-workloads-sources.json)，运行证据见 [evidence](../workloads/evidence/public-workloads-2026-11-29/manifest.json)。复算 `python micro/public-workloads/recompute.py`，它会核对 `summary.json` 能否从 `measurements.zip` 与 `release.json` 重算出来。索引见 [micro/README.md](../README.md)。

数据存放：vendored（`measurements.zip` 与 Release 附件逐字节相同，见 `release.json`）。测量日期、设备、实现提交与 runner 见 [provenance.json](provenance.json)；离线复算 `python micro/public-workloads/recompute.py`。
