# 按每卡占用率调整双卡写入准入

在[双卡动态写回配置](qwen35-writeback.md)的 `kv_connector_extra_config` 中可显式选择实验策略。默认仍为 `always`。

```json
{
  "mode": "dynamic",
  "dynamic_store_mib": 8192,
  "snapshot_stride": 128,
  "write_back": true,
  "write_min_tokens": 4096,
  "admission": "adaptive",
  "admission_threshold_pct": 50
}
```

每次预留前按已分配页数判断，包含同一步内先前的预留。低于阈值时允许首次写入，达到阈值时要求相同完整前缀已出现过。跨过阈值的那份快照可以写入。阈值为 1 到 99 的整数百分比，省略时取 50。长度、隐私、容量、异步暂存和双卡确认检查仍然生效。

调度器从空库阶段就跟踪前缀。历史最多保留 4,096 个边界键，每个符合条件的请求在入队时观测一次。重启后已分配页数从索引恢复，访问历史重新积累。已有快照仍可读取。库满时会跳过新写入，策略本身不回收页。

回滚时删除阈值选项并改回 `always` 或 `second_touch`。此配置只验证了离线推算和 CPU 调度行为，尚需 TP2 设备验证。
