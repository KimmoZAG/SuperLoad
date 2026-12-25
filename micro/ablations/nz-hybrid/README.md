# 原生 NZ 整页与条带修复回载

在昇腾 910B2 上回放 Mooncake Tool & Agent、Mooncake Conversation、百炼 To-B、百炼 To-C 和 FreeInference 的 64 对请求。沿用公开负载的文件页序和到达条件，使用容器 `/tmp` 的 Direct I/O。两种方法均使用 AIV 分发，各运行两轮，覆盖同时到达和高回载量请求早到 25 ms，共 512 个计时窗口。526 次抽样 NZ 页回读全部通过。公开计划不包含物理槽位写入记录，实验只在低回载量请求的目标页上人工注入首条带覆盖。 [公开负载设置](../../workloads/public-workloads.md)

旧的全条带布局即使回载整页，也要把每个 8 MiB 页分成 4,096 个目标写入段。在前一轮同机回放中，高回载量请求的上传阶段中位耗时达到原生 NZ 整页的 3.3–7.5 倍。混合回载为整页保留原生的八个连续 K/V 分量，并为每页多存一份 1 MiB 的首条带。原物理块可复用且覆盖范围落在首条带内时，只回载该条带。其余情况走原生整页路径。两种回载共用读与 H2D 优先级和动态分块调度。

高回载量请求早到 25 ms 时，低回载量组的 HBM 就绪 P95 如下。

| 公开负载 | 原生 NZ 整页（ms） | 混合回载（ms） | 降幅 |
| --- | ---: | ---: | ---: |
| Mooncake Tool & Agent | 56.42 | 38.45 | 31.8% |
| Mooncake Conversation | 41.85 | 32.22 | 23.0% |
| 百炼 To-B | 49.84 | 44.37 | 11.0% |
| 百炼 To-C | 57.18 | 47.90 | 16.2% |
| FreeInference | 40.83 | 30.38 | 25.6% |

同时到达时，五组中的两组 P95 下降，三组上升。双请求吞吐在十个条件下变化 −1.5% 至 +18.2%，中位数为 +2.9%。HBM 就绪时延从单请求提交计至最后一段写入完成，P95 为两轮最近秩 P95 的中位数。吞吐按逻辑 KV 字节数除以两个请求均达到 HBM 就绪的累计时间计算。这组数据衡量指定覆盖条件下的微测效果，真实服务中的块复用率和端到端收益仍待测量。

## 复跑

从仓库根目录执行。按 [设备分发内核说明](../../../docs/library.md#在-hbm-中分发离散页) 构建 AIV 共享库。`--data-dir` 指向支持 Direct I/O 的测试盘。微测在打开设备前核查服务器进程和 NPU 占用。

```sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
work=runs/nz-hybrid-replay
mkdir -p "$work"
unzip -q micro/ablations/nz-hybrid/measurements.zip 'plans/*' -d "$work"

python3 -m micro.ablations.nz_repair --device 0 --io direct --rounds 2 \
  --arm native-full --arm hybrid-repair --max-corpus-mib 6500 \
  --scatter-library build/scatter/lib/libsuperload_scatter.so \
  --data-dir /tmp/superload-nz-hybrid --output "$work/result" \
  --plan "$work/plans/tool-agent/plan.json" \
  --plan "$work/plans/mooncake-conversation/plan.json" \
  --plan "$work/plans/qwen-to-b/plan.json" \
  --plan "$work/plans/qwen-to-c/plan.json" \
  --plan "$work/plans/freeinference/plan.json"
```

[汇总 JSON](summary.json) · [公开负载计划与逐窗口数据](measurements.zip) · [微测入口](../nz_repair.py)

数据存放：in-repo（无 Release，`measurements.zip` 是唯一副本）。测量日期、设备、实现提交与 runner 见 [provenance.json](provenance.json)；离线复算 `python micro/ablations/nz-hybrid/recompute.py`。
