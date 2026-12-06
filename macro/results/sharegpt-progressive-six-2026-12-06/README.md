# ShareGPT 六方法端到端回放

单张昇腾 910B2，Qwen2.5-3B-Instruct，vLLM-Ascend 0.23.0，BF16 ND KV，Direct I/O。六种方法统一启用 `FULL_DECODE_ONLY`，最大并发序列数为 64。每种方法计时回放一轮，覆盖同一批 64 个连续 ShareGPT 会话中的全部 213 条用户请求。输出上限为 256 token，遇到模型结束符可提前返回。

六种方法共享同一份历史 KV 快照和会话到达计划，使用 378 MiB 主机暂存空间、144 MiB 主机缓存及 6 GiB 设备 KV 预算。完整 SuperLoad 在读取和 H2D 两阶段优先推进低回载量请求，高回载量读取块按 8、4、2 页递减，连续两轮没有新的低回载量请求后恢复到 8 页。完整 SuperLoad 缓存 XOR 校验页，其他方法缓存同容量的原页。Bidaw、Strata I/O 和 Libra 使用同一连接器内的相应回载机制。

## 首 token 延迟与吞吐

| 方法 | 1–6 页首 token P95（ms）↓ | ≥7 页首 token P95（ms）↓ | 总体首 token P95（ms）↓ | TPOT P95（ms）↓ | 生成吞吐（token/s）↑ | 请求/s ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FIFO | 370.02 | **378.04** | **373.26** | 25.46 | 559.60 | 2.49 |
| Round Robin | 366.50 | 552.78 | 473.80 | 25.73 | 549.60 | 2.44 |
| Bidaw Disk-HRRN | 373.77 | 556.90 | 491.11 | 25.67 | 560.69 | 2.50 |
| Strata I/O | 497.74 | 802.07 | 608.02 | **24.73** | 562.25 | 2.51 |
| Libra | **319.25** | 543.16 | 436.44 | 25.11 | 551.98 | 2.43 |
| 完整 SuperLoad | 332.03 | 480.75 | 423.56 | 24.96 | **567.81** | **2.52** |

分组依据为匹配的历史 KV 页数。每种方法有 87 条请求匹配 1–6 页，72 条匹配至少 7 页，54 条无需回载。总体 P95 包含全部请求。本次回放没有达到 128 MiB 的单请求回载。TPOT 是单条请求首 token 之后的平均生成间隔，再跨请求取 P95。

完整 SuperLoad 的生成吞吐比 Strata I/O 高 1.0%。1–6 页组的首 token P95 比 Libra 高 4.0%，≥7 页组和总体首 token P95 分别比 FIFO 高 27.2% 和 13.5%。

六种方法均通过热身 HBM 回读核对，日志均记录 ACLGraph 回放。六组实际均从文件读取 4,608 MiB。完整 SuperLoad 恢复 32 页，其余方法各命中 32 个原页。逐请求输出序列的差异记录在汇总 JSON 中。

## 离线复算

从仓库根目录运行。

```sh
python -m zipfile -e macro/results/sharegpt-progressive-six-2026-12-06/measurements.zip runs/sharegpt-progressive-audit
python -m macro.sharegpt_serving audit --work runs/sharegpt-progressive-audit
```

[汇总 JSON](summary.json) · [逐请求记录、日志和运行源码](measurements.zip) · [真机复跑设置](../../protocol.md)
