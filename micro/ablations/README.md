# 消融实验

按 [overview.md](../../overview.md) 的三个设计点分节。每节给出 runner、结果目录、状态与离线复算命令。目录约定见 [CONVENTIONS.md](../CONVENTIONS.md)；各结果目录的 `provenance.json` 记录测量日期、设备、实现提交与数据存放方式。

[项目报告](https://kimmozag.github.io/SuperLoad/#ablations) · [下载 runner、计划与逐块测量](https://github.com/KimmoZAG/SuperLoad/releases/download/results-priority-ablations-2026-12-01/superload-priority-ablations-910b2.zip)

读优先与 H2D 优先两个实验在同一张昇腾 910B2 上、每个条件内用完全相同的请求对比较两种策略。读实验改变哪个请求获得下一次读取；H2D 优先实验在保持按大小优先读取的前提下，改变哪个已就绪的块获得下一次 host-to-device（H2D）拷贝。回载时延从请求的计划到达时刻计至其最后一次必需的 H2D 拷贝完成。

五方法参考覆盖同样的五份请求计划。读优先的每份计划在 Buffered I/O 和 Direct I/O、两种到达间隔下都有参考；H2D 优先使用三个 Mooncake Tool & Agent 配置的 25 ms 窗口和百炼 To-C 的 Buffered I/O 窗口。五方法运行使用各回载器自己的配置，配对消融运行固定其他设置，以测量单条派发规则的效果。 [Mooncake Tool & Agent 参考](../workloads/comparison.md) · [四组公开负载参考](../workloads/public-workloads.md)

## 设计点 1 · 跨请求的双阶段调度

### 读优先（以固定分块轮转为对照）

两个请求都可读时，轮转在每块之后交替；按大小优先的策略可以为待读 KV 字节更少的请求连续读两块。两臂都使用 16 MiB 块、一个读取线程、深度为二的读队列、三个主机暂存槽（共 96 MiB）和 FIFO 拷贝派发。五个 cohort 共 64 个不同请求对。每对在两种到达顺序（同时到达、高回载量请求早到 25 ms）、普通 Buffered I/O 和 Direct I/O 下各回放四轮流。每个条件内两臂使用同一张物理卡。前四个 cohort 使用设备 6；全部 FreeInference 条件在工作区中断后于设备 2 重跑，未完成的那次不计入。

| 到达条件 | 低回载量组（8–32 MiB）P95 降幅 | 高回载量组（≥128 MiB）P95 变化 | 双请求吞吐变化 |
| --- | ---: | ---: | ---: |
| 同时到达 | 18.6% 至 48.5% | −1.9% 至 +6.0% | −0.69% 至 +0.45% |
| 高回载量请求早到 25 ms | 16.3% 至 30.1% | −2.9% 至 +14.5% | −1.50% 至 +0.95% |

每个区间跨五个 cohort 和两种 I/O 模式。每个 P95 是四个轮级最近秩 P95 的中位数。每 cohort 只有 5–16 对，因此轮级 P95 等于该轮最大值。低回载量改善的配对 bootstrap 区间在两个百炼 To-B 的 25 ms 条件下包含零。高回载量 P95 增幅最大的是 FreeInference、Direct I/O、该间隔。 [逐条件结果与区间](read-priority/conditions.csv) · [按块数分组的结果](read-priority/by-small-size.csv) · [图](read-priority/figures/read-priority.pdf)

### H2D 优先（读优先固定）

两臂共用 SuperLoad 的读策略、自适应块大小和缓冲配置。每次拷贝派发时，FIFO 臂选最早就绪的块，优先臂可以把低回载量请求的就绪块提到 FIFO 队首之前。两臂使用相同的时间戳插桩。每行含 16 对请求、每对四轮、两种策略，高回载量请求早到 25 ms。

| 负载与 I/O | 优先臂中改变了派发顺序的运行数 | 低回载量完成时间的配对增益（ms，95% 区间） |
| --- | ---: | ---: |
| Mooncake Tool & Agent，Direct I/O | 0/64 | −0.141（−1.234, 3.812） |
| Mooncake Tool & Agent，Buffered I/O | 0/64 | +0.051（−0.108, 0.456） |
| Mooncake Tool & Agent，Buffered I/O 加锁页内存 | 3/64 | +0.109（−0.230, 0.390） |
| 百炼 To-C，Buffered I/O | 0/64 | +0.018（−0.185, 0.195） |

正增益表示最后一块 KV 更早到达加速器。先对每个请求对取各轮配对差的中位数，再取跨请求对的中位数。在已发布 87.2% 全回载器对照的百炼条件里，FIFO 拷贝派发从入队起的中位耗时为 0.023 ms，改变拷贝策略在该条件下没有产生任何越序。**这是负结果**：读优先已经让低回载量块先进队，`_select` 找到的通常就是队首，因此拷贝优先被读优先吸收。 [Mooncake 事件汇总](copy-priority/measured/summary.json) · [百炼事件汇总](copy-priority/bailian-job/measured/summary.json)

### XOR 校验页

[校验页消融](parity_cache.py) 对比 XOR 缓存、直接缓存任一原页和无缓存三种做法，测量现有 Tool & Agent 争用用例上的单个 DRAM 缓存槽。选项见 `python -m micro.ablations.parity_cache --help`。

## 设计点 2 · 随请求争用状态调整传输粒度

### 风险模型选块（当前策略）

[12 分钟 Mooncake Tool & Agent 连续回放](mooncake-continuous-12m/README.md) 在同一个连续留出窗口上对比固定 2 页、`ReadChunkPolicy` 自适应 2/4/8/16 页和固定 16 页。runner 为 [mooncake_window_chunks.py](mooncake_window_chunks.py)。

### 递进减半（策略已替换）

[分块消融](progressive_chunks.py) 对比大回载的固定 2 页、固定 8 页和当时的 8→4→2 递进策略。三臂都使用 SuperLoad 的读优先与 H2D 优先、相同的低回载量块大小与暂存容量，以及关闭主机 KV 页缓存的 Direct I/O。合成负载单独发起一次 180 MiB 回载，或在 25 ms 后加一个低回载量请求，或在 90 ms 内陆续加五个低回载量请求。runner 在预热阶段校验 HBM 内容，并记录实测到达时刻、派发的大回载块大小、存储读调用数和从提交到 HBM 就绪的时间。 [昇腾 910B2 结果与原始测量](progressive-chunks/README.md)

该实验验证的 `min_chunk_pages` 递进减半已被 `ReadChunkPolicy` 风险模型选块取代；数据本身仍然有效，它隔离出的是「低回载量到达时首个大块已经下发、缩块无法缩短该次读取」这一机制，真实轨迹回放看不出来。

在已确认空闲、加载了 CANN 的昇腾主机上运行，输出目录必须是目标文件系统上的新目录。

```sh
python -m micro.ablations.progressive_chunks --output /path/to/storage/new-run
```

## 设计点 3 · AIV 辅助的共享 KV 回载

[AIV 分段搬运与共享 KV 复用](aiv-reuse-bailian-to-c/README.md) 含两项实验：实验一在锁页 DRAM 到 72 个分散 HBM 地址的同一份 KV 页写入上，对比逐段异步 DMA 与一次 kernel 提交的 AIV 直读映射 DRAM；实验二在相同的低回载量优先调度下对比是否共享暂存中已就绪的相同 KV 页或在途读取。runner 为 [../workloads/shared_reload.py](../workloads/shared_reload.py)。

## 数据布局与修复（跨设计点）

- [原生 NZ 整页 vs 首条带修复](nz-hybrid/README.md)：历史口径。在 64 对公开负载请求上测量首条带修复，整页保留原生 NZ 传输路径，归档含回放计划与配对测量。runner 为 [nz_repair.py](nz_repair.py)。
- [跨页 NZ 前缀复用拆解](nz_prefix_reuse.py)：在 DeepSeek-V2-Lite 页几何下做配对单 NPU 拆解，对比整页回载、HBM 前缀复用与在途暂存复用。
- [空闲 KV 块原位修复](hbm_repair.py)：对比整页回载与对空闲块的原位修复。

## 离线复算

每个结果目录都有 `recompute.py`，直接读本目录的 `measurements.zip`，不需昇腾设备；与 `summary.json` 不一致时退出码非零。从仓库根目录运行：

```sh
python micro/ablations/progressive-chunks/recompute.py
python micro/ablations/mooncake-continuous-12m/recompute.py
python micro/ablations/nz-hybrid/recompute.py
python micro/ablations/aiv-reuse-bailian-to-c/recompute.py
```

读优先与 H2D 优先的逐条测量只在 Release 附件里（2,048 条读策略运行和 512 条拷贝策略运行）。解包该 ZIP 后在其根目录运行以下命令，同样不需要加速器。归档还含各份回放计划、逐条件设置、配对效应和 FreeInference 重跑清单。

```sh
python -m pip install numpy matplotlib
python read-priority/summarize.py read-priority
python read-priority/plot.py read-priority
python copy-priority/summarize.py copy-priority/measured
python copy-priority/summarize.py copy-priority/bailian-job/measured
```

## 真机重放

使用装有 CANN 的 Linux、一张空闲的昇腾 910B2 和支持 Direct I/O 的存储。原始普通 Buffered I/O 配置使用 NUMA 节点 2。在解包后的归档目录中加载 CANN 环境，把 `repo` 设为包含测量提交的本地克隆。两个 patch 各自独立应用于该提交。

```sh
bundle=$PWD
repo=/path/to/SuperLoad
base=0db12071d6bb7cf1813db1c8a8542e1f20feb6a6
work=$(mktemp -d)
for experiment in read-priority copy-priority; do
    mkdir "$work/$experiment"
    git -C "$repo" archive "$base" superload | tar -x -C "$work/$experiment"
    cp "$bundle/$experiment/run.py" "$bundle/start_if_idle.py" "$work/$experiment/"
done
(cd "$work/read-priority" && patch -p1 < "$bundle/read-priority/read-policy.patch")
(cd "$work/copy-priority" && patch -p1 < "$bundle/copy-priority/timing-and-policy.patch")
cp -r "$bundle/read-priority/plans" "$work/read-priority/"
cp "$bundle/copy-priority/plan.json" "$work/copy-priority/"
```

在被测存储上生成确定性的 page-first 语料，需容纳 864 个 8 MiB 页。每次重放前检查服务器进程和 NPU 占用，一次只跑一个实验；启动器会在开始前再检查一次。

```sh
corpus=/path/to/storage/new-corpus
cd "$work/read-priority"
python - "$corpus" <<'PY'
from pathlib import Path
import sys
from superload.benchmark.prefix import CORPUS_SEED
from superload.dataset.corpus import generate
from superload.dataset.prefix import GEOMETRY
generate(Path(sys.argv[1]), GEOMETRY, CORPUS_SEED, page_count=864, layouts=("page-first",))
PY
python start_if_idle.py "$corpus" results
cd "$work/copy-priority"
python start_if_idle.py "$corpus" mooncake-results
python start_if_idle.py "$corpus" bailian-results --bailian-plan "$bundle/read-priority/plans/qwen-to-c.json"
```
