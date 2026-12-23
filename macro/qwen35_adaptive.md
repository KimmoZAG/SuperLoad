# Qwen3.5 双卡动态写回与回载反馈对照

使用[持续访问实验](diagnostics/qwen35-value-20261222/README.md)的同一组 8 条百炼合成输入和成本表。每组使用独立的新进程和空库，禁止其他客户端。目标是区分热点识别、异步暂存、批内重叠和回载反馈的影响。

| 组 | 相对上一组增加的配置 |
| --- | --- |
| guarded | 实测读写成本表、LRU、每卡 320 MiB 和 162 MiB 在途上限 |
| recent | 连续访问间隔至多 3，至少 4 次后放大 4 倍 |
| async | 每卡 142 MiB 异步写回预算 |
| pipeline | 上一份快照写盘与下一份主机暂存重叠 |
| feedback | 权重 0.25、30 秒过期、两次确认 10% 偏移 |

## 步骤

复用[版本及启动参数](diagnostics/qwen35-value-20261222/identity.json)，使用包含上述选项的插件构建。将安装该插件的独立目录置于导入路径首位，确保调度器、驱动程序和分析脚本使用同一版本。保留插件提交、wheel 摘要和服务日志。每组各执行一次下面的流程，多轮时轮换各组顺序并改用新目录。

```bash
arm=pipeline
root="$PWD/trial-$arm"
python -m macro.qwen35_adaptive --root "$root" --arm "$arm" --prepare
# 使用原服务命令并替换以下两个参数
# --scheduler-cls macro.qwen35_adaptive_scheduler.AdaptiveScheduler
# --kv-transfer-config "$(cat "$root/trial.cfg")"
# 等服务就绪后，inputs 中需有 dynamic-plan.json 和 hold4.json
python -m macro.qwen35_adaptive --root "$root" --arm "$arm" --directory inputs
# 服务停止并确认两个 worker 均退出后复算
python -m macro.qwen35_adaptive_results --root "$root" --arm "$arm"
```

每波清空本地前缀缓存。保留加盐预热、前后两组加盐对照、8 波短期重复和 16 波持续访问。每组另加 8 条顺序请求观察无竞争时的估计变化，仅单独报告。前缀身份、调度批次、两卡传输、在途上限和最终索引必须匹配。写回路径检查暂存、排队、落盘分项，异步写入完成日志可能晚于请求结束。

## 解读

可以把日志复制到另一种操作系统上复算。保留原始路径字段和以下相对目录结构，分析时将 `--root` 指到副本。
配置核对按写入机器的路径格式进行，实际文件仅从指定副本目录读取。启动请求时仍要确认服务使用本机的原目录。

```text
trial.cfg
trial.active.json
trial.jsonl
trial.rank0.jsonl
trial.rank1.jsonl
trial.decisions.jsonl
trial.steps.jsonl
trial.store/dynamic-index.json
```

离线分析需要研究仓的 `macro/value.profile.json` 和 `macro/diagnostics/qwen35-pressure-20261222/measurements.json.gz`。
两个文件都按固定摘要校验。复算无需复制 worker 的缓存数据文件。

- `measured` 只计 48 条双请求负载。双请求吞吐为生成 token 数除以计分波总时长。首 token P95、获准回载的 HBM 就绪耗时预测平均绝对误差单位为 ms。仅在同一请求集合下比较误差。
- `first_diff`、`exact_diff` 为与初始加盐对照相比的首 token 和完整序列差异数。`control2_diff` 单列末次加盐对照的完整序列差异。不能将数值差异直接归因于回载。
- `unused_writes` 只计同一阶段内没有被读取的写入，追加的单请求读取不会改善双请求阶段的统计。`multi_write_batches` 为多条写入的调度步数，为零时无法验证批内重叠收益。
- `adjusted_quotes` 统计偏离静态表的决策数。为零时需要检查采样条件与变化幅度。审计检查估计上下界、排队及准入关系，无法仅凭日志逐步还原调度器的过期时钟。
- 当前只验证了配置、归档变换与故障检测。运行 `python -m unittest discover -s macro/tests -p test_qwen35_adaptive.py` 可复核。测试里的扩展行仅供检查统计隔离，不能用于报告性能。
