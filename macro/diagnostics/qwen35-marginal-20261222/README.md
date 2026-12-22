# Qwen3.5-35B-A3B 只读回载成本校准

两张昇腾 910B2，BF16 TP2，同步 eager，Longhorn ext4，Direct I/O。沿用[压力实验](../qwen35-pressure-20261222/README.md)的 8 条百炼合成长输入与插件 1338a3e。顺序执行两次预热和 32 对请求。每次清除本地前缀缓存，同一输入在加盐重算与强制回载间交替先后。每条生成 16 个 token，32 对首 token 与完整输出都一致。只读索引前后摘要相同。

## 留出验证

每对的净收益为重算首 token 时延减回载首 token 时延，正值表示回载更快。训练与验证各两轮，使用同一批输入。单位为 ms。

| 外部 token | 训练对数 | 两卡较慢的 HBM 就绪中位数 | 旧预测 | 实测拟合 | 验证中位数 | 验证净收益超过 15 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 10 | 243.70 | 116.53 | 81.21 | 83.08 | 9/10 |
| 6144 | 6 | 302.01 | 204.17 | 48.82 | 56.20 | 5/6 |

沿用压力实验的线性假设（55 微秒/token、800 MiB/s、固定 20 ms）。验证 16 对上的净收益平均绝对误差从 88.51 降至 22.11 ms。按两种估计和 15 ms 余量，这两种长度在无排队时均会放行，因此误差下降本身不能证明更快。该结果只覆盖同机、同输入、串行无写入的重复试验。并发、混合读写时需另测。

## 参数

- 只用训练轮次。取 HBM 就绪时间中位数作为服务时间，加入配对净收益中位数并截断至非负值作为有效节省。该分解保留净收益，无法单独识别纯预填充算子的耗时。
- 写入时间来自上轮同步写入的 41 次和 31 次双卡观测。分别取慢卡耗时中位数 892.38 和 1116.32 ms。扣除 15 ms 余量后，估计需至少复用 14 次和 34 次才能收回写入成本。试验将估算上限设为 16，因此 6144-token 边界不会获准写入。复用上限是试验参数。
- [报告](summary.json)中的 `reload_profile` 和 `write_profile` 可分别用于支持这两项功能的维护仓插件。配置、版本、启动参数和摘要见[环境记录](identity.json)。[测量文件](measurements.json.gz)已移除原始提示和输出序列。

## 复算

研究仓根目录执行以下命令，使用 Python 标准库和仓内模块。

```bash
python -m macro.qwen35_marginal_results macro/diagnostics/qwen35-marginal-20261222/measurements.json.gz
python -m unittest discover -s macro/tests -p 'test_qwen35_marginal.py'
```

上机复测需按[双卡写回实验](../../qwen35_writeback.md)准备原始计划，使用记录的只读索引、相同布局与配置。将 path 指向快照目录，stats_path 指向新目录内的绝对前缀 fit。服务监听回环地址，只连接一个客户端。在空目录中保存 fit.cfg 和索引副本 fit-index.json。

```bash
python -m macro.qwen35_marginal_replay --directory inputs --out run/fit.jsonl
python -m macro.qwen35_marginal_results run/measurements.json.gz --export run
```
