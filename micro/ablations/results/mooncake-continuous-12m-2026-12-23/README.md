# Mooncake Tool & Agent 12 分钟连续回载

在同一张昇腾 910B2 上，固定 2 页、动态分块、固定 16 页各回放同一个 12 分钟的连续窗口。回放沿用原始到达间隔，执行顺序为动态分块、固定 16 页、固定 2 页。每组提交 474 条需要读 SSD 的请求，其中 171 条为低回载量组（8–32 MiB），146 条为高回载量组（≥128 MiB）。其余请求参与回放。三组均通过 HBM 抽样回读。 [Mooncake 公开轨迹](https://github.com/kvcache-ai/Mooncake/blob/main/FAST25-release/README.md) · [原始测量记录](measurements.zip)

三组共用 Longhorn ext4 上按页存放的 KV 文件，每页 8 MiB，均使用 Direct I/O、一个读取 worker 和三个 16 页的主机暂存槽。动态方案的候选块为 2、4、8、16 页，对超过 4 页的回载请求启用选块，低回载量请求使用至多 4 页的块。动态方案冻结上一轮选参得到的 $\pi_0$，到达率回看时长 $h=6.001$ 秒，单块阻塞预算 $d=37.609499$ ms，风险阈值 $\varepsilon=1\%$。12 分钟窗口与基准测量和参数选择窗口均无重叠。 [参数与汇总](summary.json)

## 三组对照

| 方案 | 8–32 MiB HBM 就绪 P99（ms） | 低回载量达标率 | ≥128 MiB HBM 就绪 P99（ms） | 高回载量达标率 | 回载吞吐（MiB/s） | SSD 读块提交次数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 固定 2 页 | 277.76 | 81.29% | 3,918.75 | 100% | 76.94 | 3,583 |
| 动态分块 | **164.67** | 74.85% | 4,087.69 | 100% | 76.95 | 3,018 |
| 固定 16 页 | 291.61 | 81.87% | **3,573.96** | 100% | 76.96 | 725 |

在这次单窗口、单轮对照中，动态分块的低回载量 P99 较固定 2 页和固定 16 页分别下降 40.7% 和 43.5%，达到 78.94 ms 参考时限的低回载量请求为 128/171 条，少于两组固定分块的 139/171 和 140/171 条。固定 16 页的高回载量 P99 最低，三组的高回载量达标率均为 100%。

## 数据与复算

HBM 就绪时延从回载入队计至最后一段 H2D 完成。P99 用最近秩法，对 $n$ 条时延排序后取第 $\lceil0.99n\rceil$ 条。达标率为时延不超过参考时限的请求占比。低、高回载量时限 78.94 ms 和 5,693.56 ms 来自独立的固定 16 页基准窗口。吞吐按回载字节数除以从窗口开始到最后一条请求就绪的时间计算。 [逐请求和逐块记录、回放计划及设备记录](measurements.zip) · [精确汇总](summary.json)

在本目录运行以下命令可离线复算表中数据。

```sh
python - <<'PY'
import json
from math import ceil
from zipfile import ZipFile

with ZipFile("measurements.zip") as archive:
    plan = json.loads(archive.read("plan.json"))
    measured = [json.loads(line) for line in archive.read("windows.jsonl").splitlines()]

for window in measured:
    requests = window["requests"]
    print(window["config"])
    for group in ("low", "high"):
        times = sorted(row["ready_ms"] for row in requests if row["group"] == group)
        p99 = times[ceil(0.99 * len(times)) - 1]
        on_time = sum(t <= plan["deadlines_ms"][group] for t in times)
        print(f"  {group} P99={p99:.2f} ms, attainment={on_time / len(times):.2%}")
    payload_bytes = sum(row["pages"] for row in requests) * plan["page_bytes"]
    throughput = payload_bytes / (1 << 20) * 1e9 / window["elapsed_ns"]
    print(f"  throughput={throughput:.2f} MiB/s, read blocks={len(window['reads'])}")
PY
```

## 重新回放

从仓库根目录运行。脚本读取公布的动态配置和时限，保留轨迹中的到达时间。先用 `--plan-only` 核对 `plan.json` 中的空间和请求数量。实际回放需要 Linux、CANN、空闲的昇腾 NPU 和支持 Direct I/O 的文件系统。这个窗口的 KV 文件约占 36.4 GiB，每轮使用约 53.9 GiB 的 HBM 目标空间。 [回放脚本](../../mooncake_window_chunks.py)

```sh
curl -fL https://raw.githubusercontent.com/kvcache-ai/Mooncake/3cca71daccf2a7afb8fe3f0295358f70e3a69fdb/FAST25-release/traces/toolagent_trace.jsonl -o toolagent_trace.jsonl
summary=micro/ablations/results/mooncake-continuous-12m-2026-12-23/summary.json
replay_dir=/path/to/direct-io-storage/mooncake-12m
python -m micro.ablations.mooncake_window_chunks --trace toolagent_trace.jsonl \
  --output "$replay_dir" --validate-12-with "$summary" --plan-only
python -m micro.ablations.mooncake_window_chunks --trace toolagent_trace.jsonl \
  --output "$replay_dir" --validate-12-with "$summary"
```

需要重新选参时，使用 `--continuous-16` 在独立的输出目录运行，再将生成的 `summary.json` 传给 `--validate-12-with`。
