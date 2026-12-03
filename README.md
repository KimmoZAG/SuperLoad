# SuperLoad

Agent 会话间歇推进，不同任务积累的可复用上下文规模各异。高速缓存容量有限，部分前缀 KV 会留在存储层。会话续接时，回载量不同的请求可能共用一条加载通路。

**如何缩短低回载量请求因高回载量请求占用通路而产生的等待，从而降低低回载量组的 KV 就绪尾延迟？**

SuperLoad 按页合并文件读取，把存储读和 H2D 放在两个有界阶段，并优先推进已到达的低回载量请求。它为 Direct I/O、Buffered I/O 普通缓冲和 CANN 锁页缓冲选择对应的分块和传输方式。

[Macro 测试](macro/README.md) · [Micro 测试](micro/README.md) · [研究概览](overview.md) · [参考文献](docs/references.md) · [公开报告](https://kimmozag.github.io/SuperLoad/) · [仓库结构](docs/repository.md)

## 安装 KV 回载库

使用 Python 3.10 或更新版本。从仓库根目录安装，然后运行示例。

```bash
python -m pip install .
superload-demo
```

示例在同一文件与设备后端上提交陆续到达的 8 个独立请求，对比整请求 FIFO 和 SuperLoad，分别报告两组就绪 P95、批次吞吐和完成顺序。默认使用带模拟拷贝耗时的 CPU 演示，昇腾运行方式与 Python 接口见 [KV 回载库](docs/library.md)。

## vLLM-Ascend 插件

在昇腾 910B2 上对 FIFO、Round Robin、Bidaw Disk-HRRN、Strata I/O、Libra 和 SuperLoad 统一回放 ShareGPT 请求，每条生成 16 个 token。[六方法端到端结果与原始测量](macro/results/vllm-six-methods-16-token-2026-12-03/README.md)

在昇腾 910B2 的 ShareGPT 会话回放中，新增 2/8/28 页变块配置。与同批固定 2 页 SuperLoad 相比，低回载量首 token P95 从 **563.46 ms** 降至 **523.45 ms**，生成吞吐从 **47.23** 提高到 **49.59 token/s**。固定 8 页配置的吞吐为 **52.07 token/s**，高回载量首 token P95 也更低。四种配置均使用 378 MiB 主机缓冲预算，每种配置计时六轮。 [四配置实测与原始数据](macro/results/vllm-variable-2026-11-30/README.md) · [网页对照](https://kimmozag.github.io/SuperLoad/#vllm-ascend) · [六方法首 token 对照](macro/results/vllm-six-methods-1-token-2026-12-03/README.md)

## 实测结果

下图来自昇腾 910B2 上的 Mooncake Tool & Agent 回放。对照包含原生 FIFO、Bidaw、Strata I/O、Libra、原 SuperLoad 和优化后 SuperLoad。低回载量组为 8–32 MiB，高回载量组为 ≥128 MiB。

![高回载量请求早到 25 ms 时六种方法的两组 HBM 就绪 P95 和双请求吞吐](https://kimmozag.github.io/SuperLoad/figures/method-comparison-25ms.svg)

在 Mooncake Tool & Agent 的 **16 对正式留出样本**上，优化后 SuperLoad 在三种 I/O 与主机缓冲配置、两种到达条件下的 **18/18 项**指标中领先同条件最强对照。高回载量请求早到 25 ms 时，Direct I/O 的低回载量组 HBM 就绪 P95 从原生 FIFO 的 **4,153.56 ms** 降至优化后 SuperLoad 的 **229.38 ms**。

[同时到达的图](https://kimmozag.github.io/SuperLoad/figures/method-comparison-0ms.svg) · [逐方法图表与精确数值](https://kimmozag.github.io/SuperLoad/#comparison) · [原始结果 Release](https://github.com/KimmoZAG/SuperLoad/releases/tag/results-superload-910b2-2026-11-28)

五组公开负载的 Direct I/O 实验中，在「同时到达」和「高回载量请求早到 25 ms」下，优化后 SuperLoad 的低回载量组 HBM 就绪 P95 **10/10 项领先**，较同条件最强对照下降 **45.2%–70.2%**。高回载量组 HBM 就绪 P95 和双请求吞吐在五个 Direct I/O 条件下均落后于 Strata I/O，涉及 Mooncake Conversation 和 FreeInference 的两种到达条件，以及百炼 To-B 的高回载量请求早到 25 ms 条件。两种 Buffered I/O 配置下，这两项指标在五组负载均领先。 [五组负载实测](https://kimmozag.github.io/SuperLoad/#comparison) · [公开负载实验设置](micro/workloads/public-workloads.md)

## 审计与复现实验

```bash
# 下载固定的原始记录，无需 NPU 即可校验并重算指标
python3 -m micro.workloads audit --output runs/audit/published.json

# 在具有 CANN 和 O_DIRECT 文件系统的昇腾机器复跑
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -m micro.workloads reproduce --corpus data/reproduction --output runs/reproduction \
  --device 0 --numa-node 2 --storage-label longhorn-ext4
```

真机入口固定正式测量的计划和源码提交，运行三种配置和全量 HBM 回读，并保存实际命令与环境。设备编号、NUMA 结点和存储标签可按现场调整。 [离线审计与完整复现说明](micro/workloads/reproduction.md)

正式实验的 16 对请求可从公开 Mooncake 轨迹重建，并与 Release 的计划逐字节核对。 [样本重建步骤](micro/workloads/reproduction.md#从公开轨迹重建正式样本) · [排除清单](micro/workloads/cohort-exclusions.json)

## 运行方法对照

使用 Python 3.10+。真机实测需要 Linux、昇腾驱动、CANN 和支持 `O_DIRECT` 的文件系统。

### 使用正式的 16 对留出样本

将正式测量 ZIP 中的 `plan.json` 解压到 `runs/compare-formal/plan.json`，或按下面的命令从固定版本的 Mooncake 轨迹重建。重建入口应用正式排除清单，并在输出前与 Release 的计划逐字节核对。 [正式测量 Release](https://github.com/KimmoZAG/SuperLoad/releases/tag/results-superload-910b2-2026-11-28) · [样本筛选规则](micro/workloads/reproduction.md#从公开轨迹重建正式样本)

```bash
mkdir -p data
curl -fLo data/toolagent_trace.jsonl \
  https://raw.githubusercontent.com/kvcache-ai/Mooncake/3cca71daccf2a7afb8fe3f0295358f70e3a69fdb/FAST25-release/traces/toolagent_trace.jsonl
python3 -m micro.workloads rebuild-cohort \
  --trace data/toolagent_trace.jsonl --output runs/compare-formal/plan.json
```

用当前实现运行三种配置时，复用同一计划和语料。正式测量使用 `--seed 20261128`、两轮重复。普通 Buffered I/O 的 `--numa-node` 按当前 NPU 的 PCI NUMA 节点设置，下面使用原测量机的节点 `2`。按测量提交完整复跑及执行 HBM 全量回读可使用 `python -m micro.workloads reproduce`。 [完整复现步骤](micro/workloads/reproduction.md#昇腾真机复跑)

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -m superload prefix-compare --plan runs/compare-formal/plan.json --corpus data/compare-formal \
  --io buffered --numa-node 2 --seed 20261128 --storage-label longhorn-ext4 \
  --output runs/compare-formal/buffered.json
python3 -m superload prefix-compare --plan runs/compare-formal/plan.json --corpus data/compare-formal \
  --io buffered --host-buffer pinned --seed 20261128 --storage-label longhorn-ext4 \
  --output runs/compare-formal/buffered-pinned.json
python3 -m superload prefix-compare --plan runs/compare-formal/plan.json --corpus data/compare-formal \
  --io direct --seed 20261128 --storage-label longhorn-ext4 \
  --output runs/compare-formal/direct.json
```

### 生成新的对照样本

需要另行采样时，可用上一步下载的轨迹指定样本数和采样种子。下面生成 24 对探索样本，采样过程有可能选到正式实验用过的时间窗。沿用上面的测量命令时，将计划和测量输出放在 `runs/compare-new/`，语料使用 `data/compare-new/`。

```bash
python3 -m superload prefix-comparison-plan \
  --trace data/toolagent_trace.jsonl --sample 24 --seed 20261129 \
  --output runs/compare-new/plan.json
```

[基准与指标说明](micro/workloads/comparison.md) · [单通道问题验证](micro/contention/protocol.md)

## 构建与发布

```bash
python3 -m pip install -r report/requirements.txt
python3 -m unittest discover -s micro/tests -v
python3 -m unittest discover -s macro/tests -v
python3 report/build.py
```

默认构建读取三份固定 GitHub Release 的原始测量并校验附件 SHA-256，覆盖单通道问题验证和五组公开负载的六方法对照。vLLM-Ascend 对照使用仓库中的分块实验和六方法测量。Pages 输出位于 `build/site/`，包含桌面和移动端 SVG、PDF、逐方法数值表和汇总 JSON。

本地构建时，可以给 `report/build.py` 传入以下参数，用目录中的测量覆盖对应数据源。

- `--prefix-results <目录>` 覆盖单通道队首阻塞实验。
- `--comparison-results <目录>` 只覆盖 Mooncake Tool & Agent 的六方法对照。网页首屏结果和重算临界区间也使用这批数据。
- `--vllm-results <目录>` 覆盖 vLLM-Ascend 的 FIFO 与 SuperLoad 对照。

发布 Mooncake Tool & Agent 方法对照时，将 `plan.json`、`buffered.json`、`buffered-pinned.json`、`direct.json`、`verification.json` 和 `implementation.sha256` 放在 ZIP 根目录，附测量环境。把 ZIP 上传为 Release 附件后，用标签、附件名、SHA-256 和测量提交更新[发布清单](micro/workloads/comparison-results-release.json)。审计和默认构建通过后推送 `main`，由 GitHub Actions 部署 Pages。

[问题验证原始数据](https://github.com/KimmoZAG/SuperLoad/releases/tag/results-prefix-910b2-2026-11-27) · [Mooncake Tool & Agent 方法对照原始数据](https://github.com/KimmoZAG/SuperLoad/releases/tag/results-superload-910b2-2026-11-28) · [四组公开负载原始数据](https://github.com/KimmoZAG/SuperLoad/releases/tag/results-public-workloads-910b2-2026-11-29) · [vLLM-Ascend 六方法首 token 数据](macro/results/vllm-six-methods-1-token-2026-12-03/README.md) · [vLLM-Ascend 分块对照数据](macro/results/vllm-variable-2026-11-30/README.md)

## 维护者

本仓库主要由以下两位共同维护。

- Kimmo Zhang · [995496585@qq.com](mailto:995496585@qq.com)
- Zhenye Huang · [2774557052@qq.com](mailto:2774557052@qq.com)
