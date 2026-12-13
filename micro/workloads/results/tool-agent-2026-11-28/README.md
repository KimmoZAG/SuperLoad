# Mooncake Tool & Agent 五系统回载结果

本目录保留 2026-11-28 发布的正式配对实测。详细的设备、方法、到达条件和历史实现范围见 [实验说明](../../comparison.md)，样本来源及排除规则见 [重建协议](../../reproduction.md)。

- [summary.json](summary.json)：由包内五种方法的逐窗口记录复算，`workloads.tool-agent` 下按 I/O 配置、到达间隔和方法保存小/大回载 P95、吞吐及逐轮统计；时延为毫秒，吞吐为 GiB/s。
- [measurements.zip](measurements.zip)：固定计划、三种配置的原始测量、校验、实现哈希和设备/环境记录。
- [release.json](release.json)：[原始 Release](https://github.com/KimmoZAG/SuperLoad/releases/tag/results-superload-910b2-2026-11-28) 的附件标识、SHA-256 和测量提交。

汇总采用每轮最近秩 P95 后取轮间中位数，不是合并所有轮次后的 P95。复算命令见 [结果总目录](../README.md)。原始 ZIP 保持发布时的内容和方法标识。
