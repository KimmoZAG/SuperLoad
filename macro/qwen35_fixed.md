# 固定输出缓冲区和工作区的 FIA 复测

目的在于判断保持调用方提供的输出与工作区地址不变时，同一前向中的重复调用是否仍改变数值。该实验复用[设备缓存诊断](qwen35_cache.md)的 12 波布局，在单独的双卡 eager 服务中运行，不改动推理服务默认路径。

## 操作步骤

1. 使用原始探针得到正常输出和两次普通重放结果。保留正常输出供模型继续推理。
2. 只接受两条因果解码行、未使用滑动窗口、稀疏压缩或 sink 的 TND FIA。使用后端的 `_get_fia_params` 获取按块布局的 K/V，与普通路径一样做连续化。两次方法之间核对两条查询和实际有效的 K/V。
3. 调用 `_npu_fused_infer_attention_score_get_max_workspace` 一次。每个层、每个分片分别分配一次输出、辅助输出和工作区，在该次前向内复用。四次直接调用 `npu_fused_infer_attention_score.out`，每次先清零三个缓冲区，核对地址不变。每次返回后把结果复制到主机。
4. 完成重放后，检验正常输出、查询、有效 K/V、块表、掩码及长度未变。固定调用只写独立缓冲区，重放结果不会传给后续网络层。

本实现按 vllm-ascend 提交 `5cb98caaadeff42b5b62b996e34bb2aaa29d20fd` 的普通稠密 FIA 调用参数构造。升级后端时需重新核对 `attention/attention_v1.py` 和 `device/device_op.py`。计算量、同步及主机复制均额外增加，禁止用探针时延评价服务性能。

## 运行

按[设备缓存诊断](qwen35_cache.md)配置环境。使用新的日志前缀，worker 设为 `macro.qwen35_fixed_worker.FixedWorker`。沿用只读库和解码跟踪调度器。用同一份插件、模型与输入计划，服务前后校验只读索引。

```bash
export SUPERLOAD_PROBE_PATH="$PWD/inputs/fixed"
echo single > inputs/fixed.policy
# 在隔离服务就绪后
python -m macro.qwen35_attention_replay --directory inputs --prefix inputs/fixed --plan /path/to/plan.json
# 停止服务后复算
python -m macro.qwen35_fixed_results --prefix inputs/fixed
python -m unittest discover -s macro/tests -p test_qwen35_fixed.py
```

## 如何读数

`events` 每条对应一个波次、一个 TP 分片和一个全注意力层。`differences` 依次比较第 2、3、4 次固定调用与第 1 次，每组按目标、短请求分别记录 BF16 位模式变化数、非零数值差个数、最大绝对差。位模式比较可区分正负零。数值先转为 FP32 再求差，遇到非有限值停止统计。

`changed` 为存在数值差异的记录数。`changed_pairs` 为有数值差异的行比较次数。`ordinary_changed` 为同一服务内正常输出与两次普通重放中出现过字节差异的记录数。`versus_live` 单独比较正常输出与第 1 次固定调用，不计入固定重放之间的差异。共享同一参考输出的比较彼此相关。

这里固定的是公开接口的输入、输出和工作区。内部的并行归约、硬件执行顺序以及运行时另行申请的资源均未受控。
