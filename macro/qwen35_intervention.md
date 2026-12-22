# Qwen3.5 TP2 混合批次的解码行干预

[上轮定位](diagnostics/qwen35-decode-20261220/README.md)在第 0 层 QKVZ 投影和第 2 层专家模块看到首处差异。
这里对两个位置分别执行干预。只有专用实验 worker 会启用该逻辑。实验增加矩阵计算、CPU 同步与日志开销，
不能据此推断吞吐或上线收益。

[双卡实测与分组统计](diagnostics/qwen35-intervention-20261222/README.md)包含两次顺序相反的完整对照。

## 四种条件

每个目标先单独运行。随后加入指定的同批请求，每组正序和倒序各执行一遍。

- control 保留原始投影。
- qkvz 单独重算第 0 层 QKVZ 投影的解码行。
- expert 单独重算第 2 层共享专家 gate_up_proj 的解码行。
- both 在这两个位置都重算解码行。第二处读取实际传入的隐状态，包含第一处干预可能造成的变化。

仅在含解码和预填充的混合步中干预。原始投影先照常运行，保留输出的预填充行和偏置。
对位于矩阵开头的解码行使用同一权重，另算一次小矩阵，写入输出副本。
若投机解码、填充或元数据不符合测试布局则停止。该实验不替换路由、其它专家或注意力缓存。
共享专家与整个 MoE 模块的数值影响须分别解释。

## 负载和限制

默认复测合成输入 153 号，分别配 132、140 号。传入原始 ShareGPT 计划后另加 6 条
[两套回载输出不同的输入](results/qwen35-tp2+sharegpt/README.md)，交替配 70 和 885 token 的合成请求。
计划 SHA-256 必须与原始档案一致。每波重置本地前缀缓存，所有请求加盐以强制本地重算。
这些组合只用于分离投影的批次效应，无法代表原始的四并发存储回载流程。

## 执行与复算

按[解码实验](qwen35_decode.md)准备相同版本的模型、TP2 vLLM Ascend 环境、只读动态库和
合成输入。沿用同步 eager、成本策略与 DecodeTraceScheduler，使用新的文件前缀，
将 kv_connector_extra_config.stats_path 和 SUPERLOAD_PROBE_PATH 都设为该前缀的绝对路径。
启动服务时附加 `--worker-cls macro.qwen35_intervention_worker.InterventionWorker`。
测试期间只能有一个受信客户端，服务只监听回环地址。不要并行运行其它探针。

```bash
export SUPERLOAD_PROBE_PATH="$PWD/inputs/intervention"
echo single > inputs/intervention.policy
# 使用上述参数启动隔离服务，等待健康检查成功
python -m macro.qwen35_intervention_replay --directory inputs --prefix inputs/intervention --plan /path/to/plan.json
# 客户端完成、服务停止后
python -m macro.qwen35_intervention_results --prefix inputs/intervention --include-text
python -m macro.qwen35_intervention_report --prefix inputs/intervention --include-text > report.json
```

只跑合成输入时，同时移除 `--plan` 和 `--include-text`。计划文件保留在本地。
复算要求目标独立完成预填充，首个解码步与指定请求混排一次，两卡日志与调度区间、批次顺序、
目标行数和干预条件相符，预填充产生的第一步候选分数一致，且没有存储读写。
如条件不满足，保留原始日志，另用新前缀重跑完整对照，不拼接不同进程的波次。

每组输出包含与单独运行对比的首处分叉、与未干预混排对照的完整输出一致性，以及首个解码步的候选分数变化。
分叉为 null 表示完整输出一致。即使投影摘要发生变化，也要分别核对首个解码步的候选和最终输出。
离线测试复用旧版的未干预分数和模拟观测，仅用于校验复算器。

```bash
python -m unittest discover -s macro/tests -p 'test_qwen35_intervention*.py'
```
