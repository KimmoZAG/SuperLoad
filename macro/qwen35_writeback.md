# 双卡选择性写回与数值复测

本实验测量从空库出发的首次写入和两轮重放。只读库实验见[回载成本对照](qwen35_cost.md)。本实验属于开关诊断，单独保存在 [diagnostics](diagnostics/qwen35-writeback-20261218/README.md)。

## 服务和输入

- 使用同一台双昇腾 910B2、Qwen3.5-35B-A3B BF16、TP2、eager、同步引擎调度。命令参数、双卡软件版本和文件校验在 [identity.json](diagnostics/qwen35-writeback-20261218/identity.json) 中。
- 对照插件为 [0.6.0](https://github.com/vLLM-HUST/SuperLoad/tree/9e2a7c1)，实验插件为 [0.7.0](https://github.com/vLLM-HUST/SuperLoad/tree/0a6d3b1)。服务环境仅安装对应 wheel。客户端在研究仓根目录运行。避免让研究仓的同名 Python 包覆盖服务安装。
- 下载与[动态实验](qwen35_dynamic.md)相同的百炼匿名块轨迹，用下方命令校验并重建输入。只使用记录 129–192。前 129 条不参与本次建库，记录号从 0 起算。合成输入保留块重复关系，不具备原始语义。
- 每次启用独立的私有端点。重置接口需要 `VLLM_SERVER_DEV_MODE=1`，请绑定到回环地址，关闭外部访问。客户端依赖 aiohttp。每波开始前调用重置本地 APC 的接口，等待成功响应。

```bash
mkdir -p inputs
python -m macro.qwen35_cost_replay --directory inputs --trace /path/to/qwen_traceA_blksz_16.jsonl
```

## 写入组

每组从全新进程和独立空目录启动，保留 [TP2 指南](https://github.com/vLLM-HUST/SuperLoad/blob/0a6d3b1/docs/qwen35-writeback.md) 中的调度器，启用成本回载。使用 `SuperLoadHybridConnector`，角色为 `kv_both`。归档中各组的 `config` 是移除了 `path` 和 `stats_path` 的 `kv_connector_extra_config`。服务端的 `stats_path` 指向同名日志前缀，`path` 指向独立的 `<name>store`。每组结束后等待两卡退出。

| 组名 | 写入策略 | 每卡异步预算 | 用途 |
| --- | --- | ---: | --- |
| base | 0.6.0 默认同步写入 | 关闭 | 含短前缀的对照 |
| async | 0.7.0，至少 4096 token | 256 MiB | 异步写回 |
| sync | 0.7.0，至少 4096 token | 关闭 | 单独测量筛选 |
| stable | async 配置，进程设置 VLLM_BATCH_INVARIANT=1 | 256 MiB | 检验后端数值路径，独立建库 |

一次只运行当前服务对应的一条客户端命令。稳定性模式依赖后端支持，启动失败时保留失败证据，不能按成功样本计分。

```bash
python -m macro.qwen35_write_replay --directory inputs --out base.jsonl
python -m macro.qwen35_write_replay --directory inputs --out async.jsonl
python -m macro.qwen35_write_replay --directory inputs --out sync.jsonl
python -m macro.qwen35_write_replay --directory inputs --out stable.jsonl
```

每组先加盐预热 8 条，再按固定顺序各处理 64 条。每波 8 条同时提交，每条贪心生成 16 token。没有跨服务随机化，各组的时间差可能包含磁盘和调度波动。

1. `control` 加盐重算，作为组内输出参照。
2. `cold` 首次无盐访问，外部库初始为空。
3. `repeat` 第一次无盐重放。
4. `control2` 再次加盐重算，检查参照自身波动。
5. `repeat2` 第二次无盐重放。

首轮加重放的合计吞吐按 3072 个输出 token 除以 24 波耗时之和计算。计时从客户端发起并发请求直到该波全部流式响应完成。模型启动、加盐对照和重置接口不计时。后台落盘可能延续到响应之后，未强制每波等待持久化，故该吞吐是服务响应指标。两卡的写入记录和退出后索引另行核验。

## 重启与数值检查

在普通数值模式下保存 `asyncstore/dynamic-index.json` 的副本为 `async.index.json`，重启 0.7.0 实例重新打开该库，移除两个写入选项，设 `write_back=false`、`verify_load=true`，统一使用 `verify` 统计前缀。先串行再八并发。串行子集包括全部长度至少 4096 的输入以及上次试验出现首 token 差异的 143 号输入。

```bash
python -m macro.qwen35_write_replay --directory inputs --out serial.jsonl --verify --single
python -m macro.qwen35_write_replay --directory inputs --out verify.jsonl --verify
cmp async.index.json asyncstore/dynamic-index.json
```

核对读回不计入性能表。首 token 和完整输出使用返回 token ID 的小端整数哈希比较，不存储原始输入、生成内容和模型权重。按客户端共同提交的波次区分回载请求、同波未回载请求和整波无回载请求。波次无法精确反映内部调度批次，组间差异只用于定位问题。

停服后、删除库文件前，在包含 `basestore`、`syncstore`、`asyncstore` 和 `stablestore` 的目录上运行下列命令。它按前缀键读取两个 rank 的有效载荷，分别计算注意力 KV 和 GDN 末态的摘要，跳过页尾填充。各进程独立生成快照，因此摘要差异也可能来自前向计算。

```bash
python -m macro.qwen35_write_digests /path/to/run --out snapshot-digests.json
```

## 离线复算

```bash
python -m macro.qwen35_write_results macro/diagnostics/qwen35-writeback-20261218/measurements.json.gz
```

复算过程检查请求顺序、两卡事件和对应前缀、写入耗时分解、成本决策、无盐读写范围、快照索引与回载后的字节校验。完整输出哈希只说明 token 序列是否相同，不能直接解释答案质量。

## 150 号请求的逐层差异

两个普通筛选组各保存 8 个相同的前缀键，只有 150 号的快照字节有差异。同步组在首次访问保存，异步组在第一次重放保存，当时同波的 148 号请求发生了回载。两次保存时生成的 16 个 token 完全相同。后来串行只读实例回载了这份异步快照，首 token 和本组重算相同，完整输出不同。

以同步快照为参照，将同一层的两个张量和两个 TP 分片合并，按 `‖异步 − 同步‖₂ / ‖同步‖₂` 计算相对差异。层号从 0 开始。两卡第 0 层均逐字节一致。第 1 层只有 FP32 GDN 末态不同，整层相对差异为 0.0377%。第 3 层注意力 KV 的相对差异为 1.3982%。数值均有限。快照只记录指定位置的状态，最早观测到差异的张量不能确定最早出现差异的算子。独立进程、保存轮次和同波请求的计算路径都可能影响结果。

以下命令不依赖 NumPy，可从每个张量的统计量复算各层差异，并核对对应的前缀和分片摘要。若仍保留两个原始库，可在安装 NumPy 后将 `--stats "$d/record-150.json"` 换为 `--scan /path/to/run --out new-stats.json` 重新计算 160 组统计量。汇总文件不包含原始张量。

```bash
d=macro/diagnostics/qwen35-writeback-20261218
key=0a0dd7b2dc95b3b2b7e8ffe5c8ec6be269802bf54ddfd47e63abca8965bf6605
python -m macro.qwen35_snapshot_diff "$d/snapshot-digests.json" "$key" --stats "$d/record-150.json"
```
