# 混合回载、分段重算和 GDN 末态复测

[实验结果](diagnostics/qwen35-mixed-20261219/README.md)记录 Qwen3.5-35B-A3B 在两张昇腾 910B2 上的调度诊断。
本轮固定前缀库，分开测量实际回载的请求、与其同一步预填充的请求和其他请求。
前一轮的空库写回实验见[选择性写回](qwen35_writeback.md)。

## 服务和输入

使用 [identity.json](diagnostics/qwen35-mixed-20261219/identity.json) 中的模型、软件和启动参数。
先按[动态实验](qwen35_dynamic.md)取得百炼匿名块轨迹，在研究仓根目录重建输入。
客户端依赖 aiohttp，服务使用回环地址和私有端口。重置 APC 需要开发模式，请勿开放外部访问。

```bash
mkdir -p inputs/store
python -m macro.qwen35_cost_replay --directory inputs --trace /path/to/qwen_traceA_blksz_16.jsonl
```

每个进程只加载对应版本的服务插件。让安装目录优先于研究仓的同名包，确保服务可以导入
`macro.qwen35_mixed_scheduler`。客户端使用研究仓代码。
服务配置使用 `SuperLoadHybridConnector` 和 `kv_both`，参考[插件指南](https://github.com/vLLM-HUST/SuperLoad/blob/a219022/docs/qwen35-prefill.md)。
每组的 `kv_connector_extra_config` 为归档中该组的 `options`，再补两个绝对路径。
`path` 指向同一 `inputs/store`，`stats_path` 指向 `inputs/组名`。

## 执行顺序

**serial** 使用 0.7.0 和原始 SuperLoadHybridScheduler。
从空库预热一条，再串行执行加盐重算、同步写入、回载、再次加盐。
写入阈值 4096 token，回载开启逐字节 HBM 校验。取 8 条长输入和 143 号短输入。
客户端完成后停服，留存索引副本。

```bash
python -m macro.qwen35_mixed_replay --directory inputs --seed --out inputs/serial.jsonl
cp inputs/store/dynamic-index.json inputs/frozen.json
```

**bench** 使用 [第一版调度实现](https://github.com/vLLM-HUST/SuperLoad/tree/305afe2)，
**confirm** 使用[加入 by_source 的实现](https://github.com/vLLM-HUST/SuperLoad/tree/a219022)。
两组均关闭写入和 HBM 校验，各自启动新服务，调度器为
`macro.qwen35_mixed_scheduler.MixedReplayScheduler`。
该实验驱动只适用于单一受信客户端。它在上一波排空后切换本地策略，
在 vLLM 更新偏移前记录接纳的预填充片段。生产环境使用固定配置。

每次仅运行当前服务对应的客户端命令。每组结束后停服，核对两卡均退出。

```bash
python -m macro.qwen35_mixed_replay --directory inputs --policy inputs/bench.policy --out inputs/bench.jsonl
python -m macro.qwen35_mixed_replay --directory inputs --confirm --policy inputs/confirm.policy --out inputs/confirm.jsonl
cmp inputs/frozen.json inputs/store/dynamic-index.json
```

- bench 每组使用相同的 8 波，每波 8 条。第一遍先加盐后允许回载，第二遍顺序相反，波次和策略顺序也反转。
- confirm 每波比较 shared 和 by_source，两者均无外部读取时调度条件相同，共用 shared 加盐重算。
  策略顺序随波次交替，第二遍反转。两个进程各自报告，避免跨进程直接计算加速比。
- 两个进程均另测 145–152 号输入，每次只允许 150 号使用外部快照，其余请求加盐。
  此处与各自同遍加盐输出及 serial 的加盐输出分别比较。预热和定向测试不计入吞吐。

## 导出与复算

首次导出时，目录包含输入、索引、两个 rank 的分片、服务配置、客户端和 worker 日志以及调度记录。
只发布脱敏归档、索引中的前缀哈希和每个 rank 的快照摘要，保留原始输入和分片在私有目录。
每个 rank 的摘要依次覆盖有效注意力 KV 和 GDN 末态，不含页尾补齐。

```bash
prior=macro/diagnostics/qwen35-writeback-20261218/snapshot-digests.json
python -m macro.qwen35_mixed_results measurements.json.gz --export inputs --store inputs/store \
  --current snapshot-digests.json --prior "$prior" > summary.json
```

复算已发布的归档不需要模型、轨迹或加速卡。

```bash
d=macro/diagnostics/qwen35-mixed-20261219
python -m macro.qwen35_mixed_results "$d/measurements.json.gz" \
  --current "$d/snapshot-digests.json" --prior "$prior" > recomputed.json
diff -u "$d/summary.json" recomputed.json
```

`mixed_state` 统计零与正偏移同一步预填充。`mixed_io` 统计实际回载与未回载同一步预填充。
两者均不统计只做解码的请求。每个未回载请求只要和回载请求同一步预填充过一次，
就归入 `same_step`，否则按同一客户端波次是否有读取归入 `same_wave_only` 或 `no_read_wave`。
`shared_control` 单独记录跨策略对照，不能将同策略内的重复性直接解释为跨策略等价。

## 同机冷写对照

使用 confirm 对应的插件，切回固定的 `SuperLoadHybridScheduler`。
复制 serial 配置，分别设置 `prefill_policy=shared` 和 `prefill_policy=single`，
按此顺序独立重启。路径分别使用 `inputs/sharedstore`、`inputs/singlestore` 两个空目录。
每组预热 8 条加盐输入，再执行一遍无盐 64 条，计入同步写回。
不进入读取阶段。停服后用 NumPy 对照 serial 目录，分别计算每张卡每层的两类 GDN 误差。

```bash
python -m macro.qwen35_mixed_capture --directory inputs --out inputs/shared.jsonl
python -m macro.qwen35_mixed_capture --directory inputs --out inputs/single.jsonl
python -m macro.qwen35_mixed_capture --directory inputs --measure --out inputs/capture.json
python -m macro.qwen35_capture_results "$d" --export inputs > "$d/capture-summary.json"
```

只复算已发布的分层统计时，运行 `python -m macro.qwen35_capture_results "$d"`。
审计要求每份快照有两个 rank、每个 rank 有 30 层、每层同时具有 BF16 和 FP32 两个平面。
每种状态按前缀汇总两张卡和所有层，以误差平方和除以串行参考的平方和后开平方。
再在两个策略都保存的前缀上做算术平均。共同前缀数量与各自保存数量分别报告。
FP32 为缓存中循环状态的存储类型，不代表模型全部使用 FP32 计算。
