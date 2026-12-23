# Qwen3.5 双卡设备 K/V 与注意力复测

[上一轮](diagnostics/qwen35-attention-20261222/README.md)的 18 对比较中，17 对在第 3 个输出位置首先观察到全注意力模块输出不同。现有日志没有设备缓存内容，无法据此区分缓存差异与内核执行差异。

## 观测点

使用相同三条目标、同一条短请求与同一调度布局。沿用原来的输入和输出摘要，并在第 4 次前向（两行均在解码）额外做以下检查。

1. 在每个全注意力层，按目标和短请求分开累积从预填充到当前步送入模块的 K、V 摘要。
2. 在 Ascend 实际选择的 PA 或 FIA 方法入口，按各自的物理块表顺序收集有效行。包括本步已写入的 K/V，排除尾部填充。两条序列的长度分别是目标输入加 2 和 71。
3. 调用原方法一次得到正常输出。沿用原始输入、缓存及元数据，另用两个临时输出缓冲区各执行一次相同方法。不会再执行缓存写入。检查两条查询、有效缓存、页序和原输出没有改变。
4. 核对 12 波、2 个 TP 分片、10 层共 240 条记录。逐波核对调度、请求顺序和原输出，并确认外部读写与决策日志为空。只输出比较结果，原始摘要应留在隔离环境。

`source_cache_mismatch` 逐项列出输入与设备内容不一致的位置。`replay_change` 列出同次前向内发生变化的行（0 为目标，1 为短请求）。`first_output_change_by_rank` 按分片记录跨波目标输出首次变化的层。字段为 true 表示对应项一致，query、source 和 cache 都覆盖两条请求。layout 只反映有效物理页序。

同次重放改变输出时应优先排查内核及其运行时状态。重复一致、跨波不同仍可能涉及页布局、工作空间、未观测的元数据和执行时序。摘要无法估计数值误差大小。观测有主机同步开销，不用于时延比较。

## 复现步骤

按[原服务参数](diagnostics/qwen35-attention-20261222/identity.json)启动全新隔离服务，仅将 worker 类改为 `macro.qwen35_cache_worker.CacheWorker` 并使用新日志前缀。要求 eager、BF16、ND 缓存、普通稠密注意力。探针匹配 vllm-ascend 提交 `5cb98caaadeff42b5b62b996e34bb2aaa29d20fd` 的 attention_v1.py。禁用图捕获、其他客户端和快照写入。

```bash
export SUPERLOAD_PROBE_PATH="$PWD/inputs/cache"
echo single > inputs/cache.policy
# 启动服务后
python -m macro.qwen35_attention_replay --directory inputs --prefix inputs/cache --plan /path/to/plan.json
# 停止服务并复核只读索引后
python -m macro.qwen35_cache_results --prefix inputs/cache
```

无卡检查可运行 `python -m unittest discover -s macro/tests -p test_qwen35_cache.py`。
安装 CPU PyTorch 后另运行 `python -m macro.qwen35_cache_smoke`，以乱序、非连续的 BF16 缓存校验两条调用路径和输出缓冲区隔离。CPU 测试使用替代函数，设备上的实际结果仍待测量。
