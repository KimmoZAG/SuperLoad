# micro/tests

CI 用 `python -m unittest discover -s micro/tests -v` 发现全部用例（`.github/workflows/pages.yml`）。共 9 个文件、76 个用例，全部离线，不需要昇腾设备。

| 文件 | 用例数 | 测什么 |
| --- | --- | --- |
| `test_library_runtime.py` | 49 | `superload/runtime.py` 与 scatter 库：Disk-HRRN 只在当前请求完成后才选等待者、LRU 混合命中与淘汰、重开文件、并发读不发布部分数据、乱序完成与故障排空、暂存槽限流、混合回载的实际字节打包、校验页从现有暂存恢复任一端点、锚点过期与回退、numpy 与原始实现双向一致、离散 extent 解码保留偏移 |
| `test_reload_pipeline.py` | 5 | 虚拟时钟 + 模拟存储读与 H2D 事件下的流水线行为：低回载量单独执行不触发大回载读写、同时到达时的读写顺序、交错准入越过已暂存的高回载量数据并复用缓冲、可分页 Buffered 在低回载量到达前限制高回载量读取、锁页流只在事件完成后回收槽位 |
| `test_comparison.py` | 4 | `workloads/comparison_data.py` 的方法集合与字节校验 |
| `test_experiment_audit.py` | 4 | `workloads/audit.py` 的执行顺序与校验记录检查、`workloads/__main__.py` 的 audit 子命令、`workloads/verify_hbm.py` 的配对校验 |
| `test_report_overview.py` | 4 | `report/overview.py` 的渲染与文档链接 |
| `test_prefix.py` | 4 | 轨迹回放与请求计划生成 |
| `test_cohort.py` | 2 | `workloads/cohort.py` 从 Mooncake 轨迹重建正式样本 |
| `test_public_workloads.py` | 2 | `workloads/public_workloads.py` 的逐轨迹采样、`rebuild_public_workloads.py` 的固定输入重建 |
| `test_release_data.py` | 2 | `report/release_data.py`：下载后校验 SHA-256 并复用缓存、校验和不匹配时在解包前拒绝 |

单独跑一个文件：

```sh
python -m unittest discover -s micro/tests -p test_reload_pipeline.py -v
```

结果数据的校验不在这里，而在 `scripts/audit_test_data.py`（SHA-256、成员数、汇总复算、反向扫描）和 `python -m micro.workloads audit`（Release 附件与测量协议）。
