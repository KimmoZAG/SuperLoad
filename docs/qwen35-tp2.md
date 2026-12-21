# Qwen3.5-35B-A3B 双卡前缀回载

本入口用于两张昇腾 910B2、vLLM 与 vLLM-Ascend 0.23、BF16、eager、纯文本以及标准解码。它是实验性入口。使用单卡 Qwen2.5 时仍选 `SuperLoadConnector`，两个入口的前缀库不可共用。

## 准备服务

复跑 2026-12-21 ShareGPT 实验时，可按[预发行版说明](releases.md)校验并安装重建的 wheel。使用该安装包时，跳过下方从 Git 安装的第一条命令，避免被主分支版本覆盖。只复算历史指标时无需启动服务。

安装本仓库的插件，并在当前服务环境加载 CANN。若已有 `VLLM_PLUGINS` 白名单，保留现有昇腾插件并追加 `superload`。下列命令假定模型目录、插件和前缀库对同一主机上的两路 worker 均可见。

```bash
python -m pip install --no-deps "git+https://github.com/vLLM-HUST/SuperLoad.git"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_HUST_SUPERLOAD_ENABLE=1
export OMP_NUM_THREADS=4
export HCCL_OP_EXPANSION_MODE=AIV
```

复算或复跑 ShareGPT 端到端实验时，使用结果归档中记录的插件提交 `de5c271e5cffd82827c7148e053bb0fd47ffa034`。向安装命令中的 Git 地址追加 `@de5c271e5cffd82827c7148e053bb0fd47ffa034` 可安装同一份源码。模型和 vLLM 版本、请求计划摘要及运行参数见 [实验运行标识](https://github.com/KimmoZAG/SuperLoad/blob/dc9521cb0d6aa9334f289961f7448ff2301b94c7/macro/results/qwen35-tp2%2Bsharegpt/identity.json)。

把配置保存到 `kv-transfer.json`。使用绝对路径，首次写入选择一个空目录。每台机器只启动一个写入服务。更换权重、精度、TP 划分、CANN 或缓存布局后重建库。同路径替换权重无法通过模型路径和 revision 自动识别。

```json
{
  "kv_connector": "SuperLoadHybridConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "path": "/root/superload-q35-store",
    "mode": "seed",
    "io": "direct",
    "policy": "superload",
    "short_pages": 51,
    "chunk_pages": 8,
    "min_chunk_pages": 2,
    "buffer_pages": 28,
    "stats_path": "/root/q35-load"
  }
}
```

```bash
vllm serve /models/Qwen3.5-35B-A3B \
  --host 127.0.0.1 --port 18355 --served-model-name q35 \
  --tensor-parallel-size 2 --dtype bfloat16 --enforce-eager \
  --max-model-len 12288 --max-num-batched-tokens 12288 --max-num-seqs 8 \
  --enable-prefix-caching --language-model-only --no-async-scheduling \
  --gpu-memory-utilization 0.83 --seed 42 \
  --scheduler-cls superload.integrations.hybrid_scheduler.SuperLoadHybridScheduler \
  --kv-transfer-config "$(cat kv-transfer.json)"
```

1. 保持混合 KV 管理开启。核对启动日志的 align 模式及 2,048-token 逻辑块。不要沿用单卡示例中的 `--disable-hybrid-kv-cache-manager` 和 `--no-enable-prefix-caching`。
2. 在隔离的 seed 服务中逐条提交正好是 2,048 整数倍的提示 token ID，使用 `max_tokens=1`。每条前缀须在一个新鲜 prefill 步内完成，不添加额外尾 token。不要提交共享已缓存块的种子、盐值、嵌入或多模态请求。
3. 停止 seed 服务。核对 `tp2-rank0`、`tp2-rank1` 的 `manifest.json` 和 `kv.bin` 都存在。两个 rank 的索引和布局必须一致。保留文件并把配置中的 `mode` 改成 `load`，再执行相同的启动命令。
4. 输入相同前缀并追加至少一个 token。vLLM 先查本地前缀，再由连接器查存储快照。首次实际命中 SuperLoad 后查两个 worker 的 `runtime_effective`。查看 `stats_path` 加 `.rank0.jsonl`、`.rank1.jsonl` 的逐请求记录。统计文件为追加写，独立实验请换新路径。不要把注册日志当作回载证据。

## 递进式分块与共享前缀

两个 rank 独立执行分块读盘和 H2D。每接纳一个低回载量请求，高回载量请求尚未提交的读块减半，最低为 `min_chunk_pages`。连续两个高回载量读块完成且期间没有新低回载量请求时，读块恢复为 `chunk_pages`。低回载量请求继续使用 `chunk_pages`。历史 2/8/28 页配置仍可通过显式 `first_chunk_pages` 和 `tail_chunk_pages` 复跑。

共享前缀使用 vLLM 混合缓存管理器提供的 2,048-token 逻辑块。只有注意力 KV 和 GDN 终态都命中时，vLLM 才报告本地命中。使用 `--scheduler-cls superload.integrations.hybrid_scheduler.SuperLoadHybridScheduler` 时，连接器可跟踪经两卡完成屏障发布的快照。拼接外部快照前，两卡的共享注意力块均需逐字节比较通过，并且本地块仍来自该快照。首次遇到一对快照时会比较文件，后续请求复用比较结果。资格不满足时，vLLM 使用本地前缀完成后续计算。双卡快照中的 128-token 内核行属于 ND 注意力布局。

如果另一个在途回载的末端是消费者所需的完整前缀，且生产者的回载范围适合消费者，请求可以等到 vLLM 发布这段前缀。两份快照的边界不同时，也需要上述逐字节比较通过。默认最多等 500 ms，超时后继续独立回载。两卡完成前，消费者无法引用还未发布的块。`prefix_wait_ms=0` 关闭等待，`prefix_reuse=false` 关闭连接器的等待与剩余块回载。普通 SuperLoad 默认启用，固定块 FIFO 默认关闭。发生剩余块回载时，`cached_prefix_tokens` 记录复用的 token 数，`storage_bytes` 记录本卡回载队列实际读取的字节数。首次比较的读盘开销计入客户端时延。

## 0.8.0 混合预填充

动态库默认使用 `prefill_policy=shared`。要分开从零开始的请求和带 GDN 末态的续算，或检查分段对输出的影响，参见[混合预填充调度](qwen35-prefill.md)。

## 0.7.0 选择性写回

可按前缀长度筛选写入，限制每卡暂存量，并让后台线程在解码期间落盘。默认保持同步。配置示例、确认时机、数值模式与停服边界见[双卡选择性写回](qwen35-writeback.md)。

## 0.6.0 可选的成本判断

已有快照命中后，可根据预填充开销、每卡回载量和当前在途页数决定是否重算。默认保留所有符合条件的命中。配置、日志核对与回滚见[双卡回载决策](qwen35-reload-cost.md)。

## 0.5.0 动态写入与短前缀

此模式用于隔离的实验服务。现有 `seed`、`load` 和单卡配置保持原样。要测试动态模式，使用独立空目录，将下面的字段合入上方 `kv_connector_extra_config`，保留 `io`、`policy` 和各分块参数。路径与统计文件前缀按实际环境修改。

```json
{
  "path": "/root/q35-dynamic-128",
  "mode": "dynamic",
  "snapshot_stride": 128,
  "dynamic_store_mib": 8192,
  "write_back": true,
  "stats_path": "/root/q35-dynamic"
}
```

启动命令保留 `--no-async-scheduling` 和 `--scheduler-cls`。调度器依赖 vLLM 0.23 的内部接口，升级前须复测。

1. 直接发送普通文本请求。对短于 2,048 token 的新提示，调度器可把末段预填充分成两步。例如 681 token 在步长 128 时先算到 640，记录该位置的真实 GDN 状态，再算剩余 41 个 token。每条请求最多尝试写入一份快照。步长可选 128、256、512、1,024 和默认的 2,048。更长提示仍取末个完整逻辑块，底层分配单位始终为 2,048。需要在新请求调度时恰好算到边界，分批和预算限制可能使本次写入跳过。
2. 每个 rank 仅写有效的注意力行与 30 层末端状态，载荷为 `10240 × 前缀 token 数 + 32194560` 字节，按 1 MiB 向上取整。两个 rank 各占一个固定长度的稀疏文件。示例数据文件合计上限 16 GiB，索引、布局和日志另计。预留足够磁盘空间，文件系统写满会导致服务报错。到预算上限后跳过放不下的条目，已发布条目继续可读。没有淘汰和自动扩容。
3. 写入包含同步 D2H、文件写入与 `fsync`，会阻塞当前批次。调度器收到两卡一致的完成确认后才原子替换索引。读取选择已提交的最长匹配，至少保留一个 token 给模型计算。本地命中优先。两个 rank 的统计分别按 `event=write`、`event=read` 核对，单次请求可先回载再扩展。低复用流量下同步写盘可能显著拖慢服务。
4. 停止服务后可保留目录并改为 `write_back=false`，以原步长和容量重新打开，验证只读回载。可在独立测试中再加 `verify_load=true` 核对 HBM 字节。输出还需单独对照。回滚到原生服务时一并移除自定义调度器、连接器配置与启用开关。

目录仅供一个受信任的 TP2 实例使用。使用 Linux 文件锁，拒绝并发打开同一分片。为不同模型版本和租户划分独立目录，禁止在运行中改动文件。无盐请求的 KV 与状态会持久化。带 `cache_salt` 的请求跳过外部读写，多模态、输入嵌入及被抢占的请求也跳过动态写入。只在有权共享和留存输入状态的环境中测试。

### 0.5.1 按复用情况写入

在动态模式配置的 `kv_connector_extra_config` 中增加 `"admission": "second_touch"`，保留上述调度器。默认 `always` 允许所有符合条件的请求尝试写入。两种策略读取相同格式的快照，更换策略不需要转换已提交的数据。

启用后，调度器在新请求入队时检查候选边界对应的完整前缀。如果近期请求中见过这个前缀，才允许为它分段和写盘。一次请求的重复调度不会提高计数。较长请求可以为后来的短前缀提供记录。例如先提交 681 token，再提交前 640 token 相同的 695 token 请求，第二条可写入 640 位置的快照，后续请求可回载。两条同时入队时，只有已经完成双卡确认的快照才能命中。

每个服务只在内存中保留最近 4,096 个边界的 SHA-256 摘要，重启清空历史。历史按前缀条数计，长请求可能占用多条。引入额外的 CPU 哈希开销，并会错过只出现两次的前缀。该选项只限制写入，命中读取仍独立执行。缺少自定义调度器时，此策略不会写入。

## 0.4.0 可选调优

在 `kv_connector_extra_config` 内设置下列字段。三个字段都可省略。升级后沿用原配置，默认仍为一个读取线程、无额外主机缓存、单请求就绪即通知。

| 字段 | 默认值 | 何时使用 |
| --- | ---: | --- |
| `read_workers` | 1 | 可选 2、3。仅适用于 SuperLoad。多路读取共用原有三个暂存区，单路 H2D 按目标偏移写入。高回载量请求可能更早就绪，低回载量请求也可能排队更久。 |
| `host_cache_mib` | 0 | 每个 rank 独立的主机页缓存容量。首次缺页按原 I/O 模式填入，逐页按最近最少使用顺序淘汰，重复命中仍需 H2D。适用于热点前缀会复用且本地 HBM 已淘汰的场景。 |
| `release_window_ms` | 0 | 在每个 worker 上以第一批提交为起点开固定窗口。窗口到期且组内全部回载完成后通知 vLLM。新请求不会延长原窗口。仅在需要减少到达抖动造成的批次变化时试用。 |

三个值均为整数。先只改一个字段并重启服务，对照相同的流量和完整输出。要复现分组实验，将以下三个值合入上方配置并将 `mode` 改为 `load`。

```json
{
  "read_workers": 3,
  "host_cache_mib": 2048,
  "release_window_ms": 50
}
```

- 两卡主机缓存有效载荷最多占用 `2 × min(host_cache_mib, 单个分片的 MiB 数)` MiB。另计暂存、索引和运行时开销。进程退出后缓存释放。加载期间保持文件和模型不变，切库要重启。高并发下同一冷页可能被重复读取。
- 每个 rank 的统计满足 `storage_bytes + cached_pages × 1048576 = bytes`。前者是读请求返回的文件字节，Buffered I/O 可能命中系统页缓存。`verify_load` 的校验读取另计。若两卡均无记录，先检查是否本地前缀已命中。
- `ready_ms` 计至最后一段 H2D 完成，`release_ms` 计至本地轮询决定放行，`release_group_size` 为本次同组放行数。不同 rank 的窗口独立，最终仍由引擎等待两卡。窗口会增加单请求等待，无法保证固定批形或逐 token 一致性。
- 回滚可删除这三个字段并重启。保留原只读分片，无需重新写入相同模型和布局的快照。

## 完整逻辑块的布局、内存和通用限制

- 每个 rank 的 10 层全注意力按逻辑块保存 K/V，一个逻辑块对应 16 行 128-token 内核块。30 层 GDN 只保存最后一个完整逻辑块处的卷积状态和循环状态。恢复时跳过前面的空块，两个 rank 都完成后引擎才继续调度。
- 一个 I/O 页为 1 MiB。每个 rank 的单个前缀占 `20 × 逻辑块数 + 31` 页，末页含 304 KiB 补齐字节。2,048 和 6,144 token 分别需要双卡合计 102 和 182 MiB。默认三个缓冲区，示例双卡主机暂存总量 168 MiB，另需每个在途请求每卡 304 KiB 的 HBM 补齐空间。
- Direct I/O 需要支持 `O_DIRECT`。Buffered I/O 的结果依赖操作系统页缓存。对照固定两页 FIFO 时设 `policy=fifo`、`chunk_pages=2`，移除 `min_chunk_pages`、`first_chunk_pages` 和 `tail_chunk_pages`，保留相同缓冲预算。
- `verify_load=true` 在提交就绪前逐段将显存读回并与文件比对。仅用于诊断，它增加了 D2H 和二次读取开销。请使用可信、只读的种子库，索引校验无法检测所有内容损坏。
- 不支持流水线并行、上下文并行、LoRA、投机解码、图模式或多写入方。vLLM 0.23 的无效块恢复分支假定单组缓存。发现传输失败会抛错并可能导致服务退出，不能依赖自动重算。回滚时移除 KV transfer 参数，取消启用开关并重启。也可用 `VLLM_HUST_SUPERLOAD_KILL_SWITCH=1` 阻止插件注册，仍须移除连接器配置。

## 实验选项 · 按连续张量区间上传

在 `kv_connector_extra_config` 中设置 `"span_upload": true` 可保留各原始张量区间。
默认关闭。读取调度、文件页、临时缓冲区和完成通知不变。每次 H2D 取当前暂存分块和一个
原始张量区间的交集。连续区间跨越文件页时，省去逐页调用。不同区间即使地址相邻也分别传输。
尾部对齐填充仍使用单独的暂存张量。该选项只影响混合缓存读取。已有本地前缀的请求
继续走逐页路径，跳过完整驻留页，并把混合页中的驻留字节写入请求私有的临时空间。

在插件仓根目录运行以下 CPU 对照。它逐次读取同样的文件，检查目标摘要、跨区间的保护字节和
读取量。每个测试只提交一个请求，未用主机缓存。小块和大块各取一个模拟布局，先放置
每块 20 个 1 MiB 注意力区间，再放置 30 组 24 KiB 与 1 MiB 状态区间并补齐至整页。

```bash
python -m superload.benchmark.span_upload
python -m unittest discover -s tests -p test_span_upload.py
```

| 前缀 token | 每卡读取量 | 常规分块页数 | 逐页拷贝次数 | 按原始区间拷贝次数 |
| ---: | ---: | ---: | ---: | ---: |
| 2048 | 51 MiB | 8 | 111 | 85 |
| 2048 | 51 MiB | 28 | 111 | 82 |
| 6144 | 91 MiB | 8 | 151 | 125 |
| 6144 | 91 MiB | 28 | 151 | 122 |

四种配置使用三个 28 MiB 缓冲区、一个读取线程，显式设置高回载量请求首块为 2 页。
这是固定分块的调用次数对照。插件默认的递进式分块仍按低回载量请求到达情况调整读取量。
实际张量顺序、混排和分块形状会影响调用次数。表中数据只反映 CPU 模拟调用，
没有测量昇腾 HBM 就绪 P95、首 token 延迟或端到端吞吐。

实机对照用同一份只读库，先在单独的核验进程同时开启 `span_upload` 和 `verify_load`，
检查两卡的每个请求。计时阶段关闭读回核验，每轮重置本地前缀缓存，
仅改变 `span_upload`，在相反顺序下复测，并同时记录两档前缀的输出摘要和延迟。

[返回安装与历史实测](../README.md)
