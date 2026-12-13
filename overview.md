# SuperLoad Overview

## What is the problem?（问题定义）

Agent 会话间歇推进，不同任务积累的可复用上下文规模各异。应用服务和生产轨迹研究记录了多步骤调用、历史 KV 复用以及不同请求类型的复用差异。 [Parrot](https://www.usenix.org/conference/osdi24/presentation/lin-chaofan) · [CachedAttention](https://www.usenix.org/conference/atc24/presentation/gao-bin-cost) · [KVCache Cache in the Wild](https://www.usenix.org/conference/atc25/presentation/wang-jiahao)

高速缓存容量有限，部分前缀 KV 会留在存储层。会话续接时，回载量不同的请求可能共用一条加载通路。按整请求串行回载时，已经开始的高回载量请求会占用通路，后到的低回载量请求只能等前者完成。

**如何缩短低回载量请求因高回载量请求占用通路而产生的等待，从而降低低回载量组的 KV 就绪尾延迟？**

基于 Mooncake Tool & Agent 线上请求轨迹的昇腾 910B2 Direct I/O 实验中，高回载量请求早到 25 ms 时，低回载量组 HBM 就绪 P95 在原生 FIFO 下为 **4.154 秒**，在优化后 SuperLoad 下为 **0.229 秒**。 [实验设置与逐方法结果](micro/workloads/comparison.md)

![左图为低回载量组在两种调度下的 HBM 就绪延迟分布，右图为实测回载中位数跨过各 prefill 参考值的配对比例。](https://kimmozag.github.io/SuperLoad/figures/recompute-crossover.svg)

## Why it matters?（问题重要性）

命中存储层的前缀 KV 后，系统可以省去对这段上下文的重复 prefill。会话续接时，模型仍需等所需 KV 进入 HBM 才能使用这些状态。回载的延迟成本因此包括读取、拷贝和等待通路的时间。

低回载量请求自身需要搬运的数据较少。排在正在执行的高回载量请求后面时，它还要承担前者剩余的服务时间。同一个请求仅因到达顺序不同，就可能在一次续接中很快就绪，在另一次续接中长时间等待。

当这段等待耗尽回载相对于重算节省的时间，缓存命中就会失去延迟优势。已有研究通过压缩传输或部分重算减少搬运开销。以 ThunderServe 报告的 **884 ms 外部 prefill 参考值**对照昇腾 910B2 的正式 Direct I/O 回载实测，高回载量请求早到 25 ms 时，**16/16 对**的低回载量请求满足优化后 SuperLoad 的跨轮中位数低于参考值、原生 FIFO 高于参考值。图中同时展示了这一比例随参考值的变化。 [CacheGen](https://doi.org/10.1145/3651890.3672274) · [KVPR](https://aclanthology.org/2025.findings-acl.997/) · [ThunderServe 附录 H 表 5](https://proceedings.mlsys.org/paper_files/paper/2025/file/c2a0e26dd9ee7d57e92bb1c24b39659a-Paper-Conference.pdf)

## Why existing works fail?（现有方法的局限性）

| 方法 | 优化对象 | 请求范围 | 通路范围 | 重叠争用处理 |
| --- | --- | --- | --- | --- |
| Bidaw | 请求顺序 | 待发请求间 | 调度队列 | 有限 |
| Strata I/O | 数据布局 | 单个请求 | 存储读取 | 间接缓解 |
| Libra | 搬运流水 | 单个请求 | 读取与 H2D | 间接缓解 |
| **SuperLoad** | **通路资源分配** | **在途与后到请求** | **读取与 H2D** | **跨请求让行** |

在本机回载实现中，Bidaw 能在多个待发请求之间分配服务顺序，这个决定在请求进入搬运通路前作出。Strata I/O 和 Libra 则改善已经开始的搬运。尤其是 Libra，已经能协调读取和 H2D 两个阶段，但流水中的资源仍服务于同一个请求。 [Bidaw §3.2](https://www.usenix.org/system/files/fast26-hu-shipeng.pdf) · [Strata §4.2.1](https://www.usenix.org/system/files/osdi26-xie-zhiqiang.pdf) · [Libra §4.2–4.3](https://www.usenix.org/system/files/nsdi26-ruan-libra.pdf)

当高回载量请求已经占用通路、低回载量请求随后到达时，**两个问题同时出现：该让哪个请求继续，以及该把通路上的哪部分资源交给它。** SuperLoad 把这两个决策放在一起。这样，后到请求可以在高回载量请求完成前推进，而高回载量请求仍能沿流水线继续搬运。

[相关工作与参考文献](docs/references.md)

## What is your key idea?（核心思想）

SuperLoad 以传输块为单位协调前缀 KV 回载的存储读取和主机到设备（H2D）拷贝，让后到的低回载量请求在高回载量请求完成前优先获得服务。两个请求可以在共享通路上交错推进，从而减轻队首阻塞，降低低回载量请求的 HBM 就绪尾延迟。在昇腾原生 NZ 布局下，SuperLoad 还可以修复 HBM 中部分被覆盖的 KV 页，减少需要搬运的数据量。

## What is your design?（技术方案/系统设计）

### 跨请求的双阶段调度

SuperLoad 将前缀 KV 回载划分为可独立提交的传输块。回载包含读取和拷贝两个阶段。读取阶段将 KV 块从存储读入主机缓冲，拷贝阶段再将其写入 NPU 的 HBM。分块使调度器能够在高回载量请求完成前，为后到的低回载量请求安排服务。

低回载量请求到达后，调度器在读取阶段优先提交其待读块，在拷贝阶段优先提交其已读完的块。当两组请求都有块可提交时，调度器限制连续优先服务低回载量请求的块数，使高回载量请求也能继续推进。两个阶段可并行服务不同请求，例如在低回载量请求的块写入 HBM 时，为高回载量请求读取下一块。主机缓冲从提交读取到 H2D 完成期间由该块占用，缓冲池容量限制可提前读入的数据量。 [I/O 与缓冲配置](micro/workloads/comparison.md#优化后-superload-的配置)

### 随请求争用状态调整传输粒度

传输块大小决定了请求切换的粒度与搬运开销。较小的块便于及时服务后到的低回载量请求，较大的块则能减少读取和拷贝的提交次数。

在当前 vLLM-Ascend 配置中，低回载量请求到达时，调度器将高回载量请求的后续块减半，最小缩至配置的下限。连续两个高回载量读块完成且期间没有新的低回载量请求到达后，块大小恢复到初始值。历史配对微测的 Direct I/O 配置采用首段、主体和尾段分块，在低回载量请求全部就绪后扩大后续块。两种策略都只调整尚未提交的块。 [动态分块专项实验](micro/ablations/results/progressive-chunks-2026-12-07/README.md)

### 原生 NZ 整页回载与首条带修复

当目标 HBM 物理块仍保留同一快照页的大部分 KV 时，SuperLoad 可以只恢复部分被覆盖的首条带。在多头潜在注意力（MLA）的原生 BF16 NZ KV 布局中，一页起始的一段 token 分布在各个通道组，形成多个离散的写入区间，这些区间共同组成首条带。SuperLoad 保留原生整页快照，并将每页的首条带单独打包到 `first-stripes.bin`。当前 vLLM-Ascend 配置的页长为 128 个 token，首条带覆盖前 32 个 token，因此条带文件的大小为整页 KV 数据的 25%。 [NZ 快照生成](macro/nz_stripe_serving.py)

连接器在回载成功后记录每个 HBM 物理块对应的快照页，并根据后续写入更新覆盖范围。修复判定采用预填充和解码写入布局下均安全的范围。只有目标块仍对应同一快照页、且能确认已有覆盖局限在首条带时，才从条带文件读取连续数据，再分散写回各通道组的对应位置。目标块对应其他快照页、覆盖超出安全范围或块的状态无法确认时，回退到整页回载，按原生布局连续写入各 KV 平面。一个请求可以混合提交整页和条带，两类搬运共用读取和 H2D 流水线。调度优先级按逻辑页数判定，暂存空间按实际传输字节数分配。 [条带修复实现](superload/integrations/vllm_nz.py) · [混合回载调度器](superload/runtime.py)

## What is the experimental plan?（实验设计）

### 公开轨迹的配对回放

依据公开轨迹中的前缀复用关系回放分层缓存。将 HBM 和主机 DRAM 均未命中、且在存储层命中的 KV 计入回载量。每个选中的时间窗取一对存储页互不重叠的请求，分别属于低回载量组（8–32 MiB）和高回载量组（≥128 MiB）。 [Mooncake 公开轨迹](https://github.com/kvcache-ai/Mooncake/blob/main/FAST25-release/README.md) · [缓存回放与取样](micro/contention/protocol.md)

| 负载 | 请求对 | 实验目的 |
| --- | ---: | --- |
| Mooncake Tool & Agent | 16 | 用工具调用和 Agent 流量检验高回载量请求造成的队头阻塞，以及 SuperLoad 能否降低低回载量组的尾延迟。 |
| Mooncake Conversation | 16 | 用同一平台的普通多轮对话检验前缀回载争用和调度收益是否复现。 |
| 百炼 To-B API 自动化 | 11 | 衡量企业 API 自动化流量中两组请求的共现率，以及共现时的调度收益。 |
| 百炼 To-C 交互聊天 | 16 | 检验另一服务平台的交互聊天流量是否也出现回载争用，以及调度收益能否复现。 |
| FreeInference 编程与助手 Agent | 5 | 用真实编程和助手会话检验长前缀回载期间，低回载量请求能否更早就绪。 |

Mooncake Tool & Agent 的实测配对来自预留时间窗。FreeInference 使用 2026-08-31 的单日轨迹，纳入高回载量不超过 2 GiB 的请求对。每对分别在「同时到达」和「高回载量请求早到 25 ms」下回放，以相同的回载内容检验到达顺序对通路争用的影响。 [Mooncake Tool & Agent 取样](micro/workloads/reproduction.md#从公开轨迹重建正式样本) · [各负载的原始记录与协议](micro/workloads/public-workloads.md)

### 历史六方法对照与评价指标

在昇腾 910B2 上比较优化后 SuperLoad、原生 FIFO、Bidaw、Strata I/O、Libra 和固定分块轮转（RR）。各负载在 Buffered I/O 普通缓冲、Buffered I/O CANN 锁页缓冲和 Direct I/O 普通缓冲三种配置下，使用相同的请求对交错运行六种方法，每种配置重复两轮。Bidaw、Strata I/O 和 Libra 在本机回载路径上分别体现请求排序、存储布局和搬运流水。 [对照方法与配置](micro/workloads/comparison.md) · [五组实测图表](https://kimmozag.github.io/SuperLoad/#comparison)

HBM 就绪时延从请求到达到最后一段 H2D 完成。我们同时报告两组请求的 HBM 就绪 P95 和双请求吞吐，衡量低回载量请求更早就绪时，高回载量请求的完成时间和整条通路的搬运效率。双请求吞吐按写入 HBM 的总字节数除以累计双请求完成时间计算。图表取两轮最近秩 P95 的中位数，每轮 5–16 对请求的 P95 对应该轮最大值。

### NZ 条带修复专项微测

使用五组公开负载的 64 对请求，在低回载量请求的目标页上人工注入首条带覆盖，对比原生 NZ 整页回载和支持条带修复的混合回载。高回载量请求早到 25 ms 时，五个负载的低回载量组 HBM 就绪 P95 均下降，降幅为 11.0%–31.8%。同时到达时，两组下降、三组上升。结果衡量指定覆盖条件下的回载收益。 [专项协议、结果与逐窗口记录](micro/ablations/results/nz-hybrid-2026-12-08/README.md)

### vLLM-Ascend 百炼 To-C 端到端回放

在同一张昇腾 910B2 和同一个存储卷上，使用 DeepSeek-V2-Lite 和 BF16 原生 MLA NZ KV，对照 SuperLoad、Bidaw、Strata I/O 和 vllm-ascend+lmcache。四个系统回放相同的 129 条预热请求和 543 条计时请求，保留轨迹中的到达间隔、共享前缀及输入输出长度，比较首 token 延迟、完整响应延迟和生成吞吐。SuperLoad 在计时请求中记录的条带修复页数为零，条带修复的机制收益由上述专项微测衡量。 [运行协议](macro/protocol.md) · [四系统结果与逐请求记录](macro/results/bailian-to-c-2026-12-10/README.md)

## What is the takeaway?（主要结论与启示）

在 **Mooncake Tool & Agent 的 16 对正式留出样本**上，优化后 SuperLoad 在三种 I/O 与主机缓冲配置、两种到达条件下的 **18/18 项**指标中领先同条件最强对照。这组结果表明，在共享通路上，低回载量请求更早就绪可以与高回载量组尾延迟下降、双请求吞吐提高同时实现。 [正式样本对照](micro/workloads/comparison.md#结果与复现)

五组公开负载的 Direct I/O 实验中，在「同时到达」和「高回载量请求早到 25 ms」两种条件下，低回载量组 HBM 就绪 P95 **10/10 项领先**，较同条件最强对照下降 **45.2%–70.2%**。在 Mooncake Conversation 和 FreeInference 的两种到达条件下，以及百炼 To-B 的高回载量请求早到 25 ms 条件下，优化后 SuperLoad 的高回载量组 HBM 就绪 P95 和双请求吞吐均落后于 Strata I/O。两种 Buffered I/O 配置下，这两项指标在五组负载均领先。 [五组负载实测](https://kimmozag.github.io/SuperLoad/#comparison)

这一结果也说明了分层 KV Cache 评估中需要关注的一个环节。存储层命中意味着已有前缀可以复用，而会话何时能够使用这些状态，取决于所需 KV 何时进入 HBM。共享通路上的排队和搬运因此直接影响缓存复用的延迟收益。**评估分层 KV Cache 时，应将共享负载下的 HBM 就绪尾延迟与缓存命中率、回载吞吐一并衡量。**
