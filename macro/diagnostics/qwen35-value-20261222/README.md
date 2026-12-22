# Qwen3.5-35B-A3B 实测成本与写入准入对照

两张昇腾 910B2，BF16 TP2，Longhorn ext4，Direct I/O。8 条百炼合成长输入，双请求同时到达，每条贪心生成 16 个 token。试验在相同的 LRU、同步写回、自适应准入与 162 MiB 在途上限下，依次加入回载成本表和写入收益门槛。

## 结果

每组 24 波、48 条计分请求。时延单位为 ms，容量为每卡 MiB。未用写入指从发布到覆盖或实验结束未被外部回载消费的快照，统计按实际页区间的最近写入来源计算。

| 策略 | 双请求吞吐 (token/s) | 首 token 中位 | 首 token P95 | 回载次数 | 写入次数 | 写入量 | 未用写入量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 线性成本 | 7.12 | 680 | 2,698 | 17 | 10 | 770 | 466 |
| 实测成本 | 7.17 | 669 | 2,818 | 16 | 10 | 770 | 557 |
| 实测成本与写入门槛 | 7.59 | 794 | 926 | 3 | 2 | 142 | 0 |

与线性成本相比，组合策略减少写入 81.6%，首 token P95 下降 65.7%，总吞吐提升 6.6%。首 token 中位数却增加约 114 ms。单独换用实测成本，获准回载的 HBM 就绪时间平均绝对预测误差由 168.88 降至 37.42 ms。两组的获准请求集合不同。单独校准后 P95 增加，未用写入量也更高。

| 阶段 | 每组波数 | 线性成本 | 实测成本 | 实测成本与写入门槛 |
| --- | ---: | ---: | ---: | ---: |
| 4 组短期重复 | 8 | 6.00 | 6.11 | 7.33 |
| 同一对持续访问 | 16 | 7.85 | 7.86 | 7.72 |

表内数值为双请求吞吐（token/s）。短期重复中，写入门槛跳过了全部 8 次写入。持续访问 148、150 号时，各自直到第 15 次到达才写入，剩下 3 波内共读取 3 次，未达到预期的 14 次复用。两次写入都有后续读取，但没有证据说明都已回本。持续热点的吞吐比线性成本低约 1.6%。

## 结果边界

- 所有 144 条计分请求首 token 均与初始加盐对照一致，完整输出一致 137 条。36 次外部读取的输出全部一致。7 条完整输出差异均未回载，其中 4 条在写入、3 条无外部传输。末轮 8 条加盐请求全部复现初始对照。各波差异见[分组报告](summary.json)。
- 试验关闭额外设备读回校验，核对了调度记录、双卡读取来源、写入范围、成本决策与最终索引。81 波全部完成。服务在完成后收到 SIGTERM，vLLM 的零超时停止过程记录了输出循环退出与资源清理警告。
- 这是合成输入的单次平衡轮换。三组使用相同的八条输入，校准与验证使用同一台机器。每个位置各出现 8 次，阶段内部并非完全平衡。每组仅 48 条计分请求，不应据此调整生产默认值或把 P95 变化外推到其它场景。

## 复核与上机步骤

[版本与配置](identity.json) · [脱敏测量](measurements.json.gz) · [校准表](../../value.profile.json) · [原压力实验](../../qwen35_pressure.md)

研究仓根目录可直接复核归档，依赖 Python 标准库和同仓已发布的压力数据。

```bash
python -m macro.qwen35_value_results macro/diagnostics/qwen35-value-20261222/measurements.json.gz
python -m unittest discover -s macro/tests -p 'test_qwen35_value.py'
```

上机需使用维护仓两项功能组合构建的插件（记录中的 plugin_tree），按原压力实验准备输入和新目录。使用 `macro.qwen35_pressure_scheduler.ValueScheduler`、同步 eager、本地回环和唯一客户端。配置中的 path 指向 run/value.store，stats_path 前缀指向 run/value，均用绝对路径。配置另存为 run/value.cfg。沿用原有六分区文件，仅使用其中三个分区，每组 320 MiB/卡。物理槽名 sync、demand、early 在本实验依次对应上表三行，三者均使用同步 LRU。每组切换前检查在途请求与页保护。

```bash
cp macro/value.profile.json run/value.profile.json
echo sync > run/value.arm
# 按记录的参数启动服务后运行
python -m macro.qwen35_pressure_replay --value --directory inputs --out run/value.jsonl --selector run/value.arm
# 停服后导出并复核
python -m macro.qwen35_value_results run/measurements.json.gz --export run --directory inputs
```
