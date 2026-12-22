# 用匿名轨迹比较容量和写入预算

在仓库根目录运行。工具只读 JSONL，输出 JSON。它不加载模型，不分配 NPU，也不修改真实前缀库。

```bash
python -m superload.benchmark.eviction trace.jsonl --capacity 8192 --budget 65536 --minimum 4096 --stride 128 --fill 129 --read-mib-s 400 > projection.json
```

输入为[百炼匿名轨迹](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/tree/5f7439c51ec248a0c585f7d90a41a6f57773b912)的 16-token 块格式，字段为 `timestamp`、`input_length`、`hash_ids`。按到达时间排序，同一时刻保持文件顺序。可用 `--stop 672` 取排序后的前 672 条。预热按原始序号划分。留 16 token 解码位置，超过 12,288 的请求计入跳过数。仅使用长度与匿名块相等关系，所有类型均当作合成文本。

- `capacity` 是每卡同时驻留上限，`budget` 是从空库开始每卡累计写入上限，均为 MiB，含预热和页填充。任何无法接纳的候选都不会导致淘汰。零写入预算等价于空库旁路。
- 保留一路旁路，对比首次、二次和自适应准入。自适应从第一条开始更新 4,096 项历史，达到半容量后要求重访。长度门槛按实际快照边界判定。
- `append` 只追加，FIFO 优先淘汰最早写入，LRU 优先淘汰最久未读取，LFU 优先淘汰本次驻留期间读取最少的快照。GDSF 优先淘汰分数最低者。分数等于最近一次淘汰的分数加上（1 + 驻留期读取次数）乘以每 MiB 的预计净节省毫秒，净节省扣除服务时间和余量后最低取零。LFU 与 GDSF 同分按最久未使用淘汰。
- `candidates` 表示最长前缀匹配，`reads` 表示通过成本判断后的模拟回载，`tokens` 为覆盖的 token 数。按[示例成本模型](qwen35-reload-cost.md)估计，无排队，每 token 55 微秒、固定开销 20 ms、余量 15 ms。读取后不会再写。`unused_mib` 统计每次写入后直到淘汰或轨迹结束都未被回载的字节折合 MiB。

每次写入假设立即可见，淘汰后假设空间可立即回收。模型没有模拟并发、写入时长、文件碎片、失效中的读取、本地 HBM、真实分批或输出差异。模拟淘汰策略不改变在线服务。请分别对照累计写入和读取量，不能据此宣称吞吐或时延收益。
