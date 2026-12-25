# SuperLoad 大回载动态分块微测

在单张昇腾 910B2 上，使用 Longhorn ext4 的 Direct I/O 和当前 `ReloadScheduler` 实测。每页 4.5 MiB，大回载为连续的 40 页（180 MiB）。三组均启用 SuperLoad 的读优先和 H2D 优先，关闭主机 KV 页缓存，小回载分块上限为 6 页，主机暂存为三个 28 页的缓冲。实验只改变大回载分块策略。

每个到达场景、每个策略计时 36 轮，共 324 个窗口。每六轮平衡三种策略的六种执行顺序。预热时逐页清零并回读 HBM，累计核对 423 页，计时不含回读。表格中的延迟从请求提交计到最后一页到达 HBM，P99 按最近秩法计算。large-only 与 one-small 场景每臂只有 36 个大回载样本（one-small 另含 36 个小回载样本），最近秩 P99 即该臂的最差一轮；small-burst 场景每臂含 180 个小回载样本，P99 为第 179 小值。吞吐为该场景所有窗口的回载字节数除以累计窗口时长，每个窗口从大回载提交到全部请求在 HBM 就绪。

| 到达场景 | 大回载分块 | 小回载就绪 P99（ms） | 大回载就绪 P99（ms） | 回载吞吐（MiB/s） | 每大回载平均读调用数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 只有大回载 | 固定 2 页 | — | 1148.5 | 303.2 | 20.00 |
| 只有大回载 | 固定 8 页 | — | 1129.6 | 337.8 | 5.00 |
| 只有大回载 | 动态 8→4→2 页 | — | 783.6 | 349.9 | 5.00 |
| 25 ms 后到达一个 4 页小回载 | 固定 2 页 | 313.3 | 1079.1 | 345.2 | 20.00 |
| 25 ms 后到达一个 4 页小回载 | 固定 8 页 | 502.6 | 1224.7 | 384.4 | 5.00 |
| 25 ms 后到达一个 4 页小回载 | 动态 8→4→2 页 | 491.2 | 929.6 | 370.8 | 6.00 |
| 90 ms 内陆续到达五个小回载 | 固定 2 页 | 410.8 | 1424.8 | 341.8 | 20.00 |
| 90 ms 内陆续到达五个小回载 | 固定 8 页 | 600.0 | 1423.2 | 340.7 | 5.00 |
| 90 ms 内陆续到达五个小回载 | 动态 8→4→2 页 | 1121.8 | 1514.0 | 361.9 | 7.94 |

只有一个小回载时，动态组 36 轮均发出 `8, 4, 4, 8, 8, 8` 页的大回载读块。P99 口径下动态组小回载为 491.2 ms，较固定 8 页的 502.6 ms 低 2.3%；作为对照，P95 口径下该对比为 +5.3%（368.6 对 350.2 ms）。两种口径都不支持动态组在该场景改善小回载尾延迟：小回载到达时首个 8 页读块已经下发，随后的缩块无法缩短该次读取。

五个小回载分别在 8、18、40、65 和 90 ms 提交，大小为 2、4、3、6 和 2 页。动态组有 34 轮发出 `8, 2, 2, 2, 8, 8, 8, 2` 页，余下两轮发出 `8, 2, 2, 8, 8, 8, 4` 页。P99 口径下动态组小回载为 1121.8 ms，高于固定 8 页的 600.0 ms（+87.0%）与固定 2 页的 410.8 ms（+173.1%）；同口径大回载 P99 也为三组最高（1514.0 ms）。吞吐方面动态组较固定 8 页提高 6.2%、较固定 2 页提高 5.9%，大回载读调用较固定 2 页少约 60%。按配对窗口做 7,000 次 bootstrap（保留窗口内五个小请求的关联），动态减固定 8 页的小回载 P99 差值点估计为 +521.8 ms，95% 区间约为 [−287.3, +636.6] ms；动态减固定 2 页为 +711.0 ms，95% 区间约为 [−32.3, +823.3] ms。两条区间都跨零或贴近零：36 轮数据在 P99 口径下无法分辨组间差异，点估计主要由个别最差窗口决定。

只有大回载时，动态与固定 8 页均发出五次 8 页读取；动态组大回载 P99 为 783.6 ms，低于固定 2 页的 1148.5 ms 与固定 8 页的 1129.6 ms，但两组固定分块之间也相差 18.9 ms，该差异与测量波动不可区分。综上，P99 口径下本微测支持的结论是：块大小决定后到小回载的尾延迟（one-small 场景 313.3 对 502.6 ms），而动态分块相对固定分块的尾延迟优势在现有 36 轮内不成立，需要更多轮数或更大样本重新检验。

[汇总 JSON](summary.json) · [逐窗口测量记录](measurements.zip) · [复跑入口](../../progressive_chunks.py)

在仓库根目录离线复算 P99 表格：

```sh
python - <<'PY'
import json
from math import ceil
from zipfile import ZipFile

with ZipFile("micro/ablations/results/progressive-chunks-2026-12-07/measurements.zip") as archive:
    windows = [json.loads(line) for line in archive.read("windows.jsonl").splitlines()]

def p99(values):
    ordered = sorted(values)
    return ordered[ceil(0.99 * len(ordered)) - 1]

for scenario in ("large-only", "one-small", "small-burst"):
    for arm in ("fixed-2", "fixed-8", "progressive"):
        ws = [w for w in windows if w["scenario"] == scenario and w["arm"] == arm]
        small = [s["ready_ms"] for w in ws for s in w["small"]]
        large = [w["large"]["ready_ms"] for w in ws]
        calls = sum(w["large"]["read_calls"] for w in ws) / len(ws)
        payload = sum(w["large"]["storage_bytes"] + sum(s["storage_bytes"] for s in w["small"]) for w in ws)
        elapsed = sum(w["window_ms"] for w in ws)
        small_txt = f"{p99(small):.1f}" if small else "—"
        print(f"{scenario}/{arm}: small P99={small_txt} ms, large P99={p99(large):.1f} ms, "
              f"throughput={payload / (1 << 20) * 1000 / elapsed:.1f} MiB/s, calls={calls:.2f}")
PY
```
