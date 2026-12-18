# Qwen3.5 双卡回载决策

从 0.6.0 开始，`SuperLoadHybridConnector` 可在外部快照命中后按预估耗时选择回载或重算。功能默认关闭。适用范围与[双卡指南](qwen35-tp2.md)相同。读取策略作用在 vLLM 分配外部目标块之前。单卡连接器不使用这些选项。

## 配置

示例适用于已有的 128-token 动态库。保留创建时的模型、权重、路径、步长、每卡容量和 TP 布局。使用专用目录，修改下方两个绝对路径，然后按双卡指南启动。测试时关闭写回，便于分开观察读写影响。

```json
{
  "kv_connector": "SuperLoadHybridConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "path": "/srv/superload/q35-128",
    "mode": "dynamic",
    "write_back": false,
    "snapshot_stride": 128,
    "dynamic_store_mib": 8192,
    "io": "direct",
    "policy": "superload",
    "short_pages": 51,
    "first_chunk_pages": 2,
    "chunk_pages": 8,
    "tail_chunk_pages": 28,
    "buffer_pages": 28,
    "reload_policy": "cost",
    "reload_costs": {
      "prefill_us_per_token": 55,
      "read_mib_s": 400,
      "overhead_ms": 20,
      "margin_ms": 15
    },
    "stats_path": "/srv/superload/q35-cost"
  }
}
```

- `reload_policy=always` 是默认值，符合条件的外部匹配按原方式回载。只在 `load` 或 `dynamic` 模式设置 `cost`，并提供上面四个数字。参数不完整时启动失败，防止无意使用未校准的配置。
- `policy` 决定已提交读取在 worker 上如何调度。`admission` 决定动态写入资格。两者与 `reload_policy` 分别控制不同阶段。
- `stats_path` 可选。目录须已存在。各文件采用追加模式，建议给每个服务分配新前缀。
- 仅在隔离的、获准共享前缀的环境测试。加盐、多模态、嵌入和本地 APC 命中沿用已有旁路条件。

## 估算方法

取匹配长度 L、每卡传输页数 P 和本服务当前每卡在途页数 Q。一页为 1 MiB。P 包含有效注意力行、30 层末端 GDN 状态和尾页补齐。两卡并行读取。

| 估算项 | 单位 | 计算 |
| --- | --- | --- |
| 可省的预填充时间 | ms | `L × prefill_us_per_token / 1000` |
| 单次回载时间 | ms | `overhead_ms + 1000 × P / read_mib_s` |
| 在途请求等待时间 | ms | `1000 × Q / read_mib_s` |
| 额外余量 | ms | `margin_ms` |

只有可省的时间严格大于其余三项之和才请求外部回载。其余情况返回外部匹配长度零，交由引擎计算。分配成功才增加 Q，调度器收到双卡完成事件再扣除。同一请求在分配前多次探测不会重复记账。

例如 4,096 token 的匹配要读 71 MiB/卡。以上配置估计省下 225.28 ms，空队列下含余量的开销为 212.50 ms，可以回载。若还有一份同等大小的快照在途，预估开销增加 177.50 ms，此时选择重算。

## 如何校准

1. 在目标并发下测量相同后缀、不同前缀长度的完整预填充，估算每多处理一个输入 token 的增量时间，填入 `prefill_us_per_token`。解码和不可避免的后缀计算不应计入。
2. 用独立的冷读和重复读试验，按较慢 rank 的 HBM 就绪时间拟合固定开销与每 MiB 的增量时间。以每卡有效带宽填入 `read_mib_s`。两个速率参数必须为正，两个时间参数可为零。
3. 根据系统抖动预留 `margin_ms`。示例数字用于复现实验。更换模型、存储、主机缓存或并发后重新标定。
4. 用相同输入交叉测量完整预填充、默认回载和成本策略。检查首 token P95、端到端吞吐、每卡回载量以及完整输出。命中率单独上升或下降都无法证明性能改善。

## 如何排查

调度器在 `.decisions.jsonl` 记录有候选快照并完成分配的请求。按 `request_id` 与 `.rank0.jsonl`、`.rank1.jsonl` 对齐。重算请求应有决策而无外部读取，实际回载请求应在两卡分别出现一条读取记录。

- `tokens` 为候选匹配长度，`allocated_tokens` 为实际分配长度。重算时后者为零。
- `pages` 和 `pending_pages` 为 P、Q。四个时间字段均为毫秒，`reload` 表示比较结果。
- Q 按未完成请求的整份页数估计，无法反映部分传输进度。模型不感知其他服务的磁盘负载、实时缓存驻留或批次形状，可能低估或高估开销。当前实现不会自动调整带宽参数。
- 写回仍可能同步阻塞，恢复的状态按字节一致也不能证明并发生成逐 token 一致。启用前应在目标任务独立验证。

回滚时同时删除 `reload_policy` 和 `reload_costs`，重启服务即可。快照格式不变，已有库无需迁移。
