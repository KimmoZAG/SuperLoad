# SuperLoad KV 回载库

使用 Python 3.10 或更新版本。本库在单进程、单设备上协调 page-first 文件到目标设备内存的读取与拷贝。安装包名为 `superload-kv`，Python 导入名为 `superload`。

```bash
python -m pip install .
superload-demo
```

也可以使用 `python -m superload.demo`。默认示例在同一个文件和 CPU 后端上跑 FIFO 与 SuperLoad，两种策略使用相同的传输块大小和缓冲池。示例真实读取文件并校验全部拷贝字节，额外为 CPU 拷贝注入可控延迟以演示通路争用。它会打印低、高回载量组的就绪 P95、整批吞吐和首轮每个请求的实际完成次序。

## 在昇腾上对照

准备 Linux、Ascend 驱动与 CANN。`--device` 使用当前进程可见的逻辑设备编号。`--work-dir` 应位于被测文件系统，可用空间约 560 MiB。默认 3 轮，Direct I/O 需要该文件系统支持对齐直读。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
superload-demo --device 0 --io direct --work-dir /path/to/storage \
  --output runs/library/direct.json
```

两种策略使用相同的存储文件、设备、传输粒度与缓冲上限。整请求 FIFO 按提交顺序完成请求，请求内部也可重叠读取与拷贝。SuperLoad 在读取和拷贝两个阶段分别优先调度低回载量请求，连续优先提交次数有上限。每轮交换策略顺序。计时前清零目标内存，计时后逐页回读比对。

JSON 记录计划与实际提交时刻、逐请求就绪延迟、每轮核验字节数和汇总。该示例使用合成请求流。正式 Mooncake 对照与原始结果、昇腾复跑入口见 [实验复现与审计](../micro/workloads/reproduction.md)。

## 接入 Python

使用方提供 page-first KV 文件和待写入的设备内存。文件应连续存放固定大小的 KV 页，`geometry.page_bytes` 必须与页大小一致。`submit` 接受源页编号和目标起始地址，按提供的页顺序写入连续目标区域。

```python
from concurrent.futures import as_completed
from time import sleep

from superload import Ascend, Geometry, ReloadScheduler

geometry = Geometry(tokens=512)
page_bytes = geometry.page_bytes

# kv.bin contains at least 20 pages in this example.
with Ascend(0) as device, device.allocate(20 * page_bytes) as base:
    with ReloadScheduler("kv.bin", geometry=geometry, device=device, io="direct") as reload:
        pending = [reload.submit(range(16), base)]
        sleep(0.025)
        pending.append(reload.submit([17, 16], base + 16 * page_bytes))
        sleep(0.005)
        pending.append(reload.submit([18, 19], base + 18 * page_bytes))
        for future in as_completed(pending):
            result = future.result()
            print(result.request_id, result.bytes_copied, result.ready_ms)
```

- 每次提交返回一个 `Future[ReloadResult]`。完成时表示请求的最后一块 KV 已写入 HBM。可用 `add_done_callback` 接收通知，或用 `asyncio.wrap_future` 转入调用方事件循环。完成回调应快速返回。
- 为每个未完成请求保留有效、足量的目标内存，各请求的目标区间须不重叠。库在作业运行期间读取源文件，使用方须保持文件内容和设备上下文有效。
- `buffer_count × buffer_pages × geometry.page_bytes` 给出主机缓冲池大小。`buffer_pages` 默认取各类传输块页数的最大值，也可显式指定以对齐不同策略的缓冲预算。`max_requests` 限制待处理及在途请求数量，达到上限时提交抛出 `BufferError`。
- `submit_scattered` 可配合 `coalesce_scattered=True` 使用。当多个文件页具有相同的分量大小，且同一分量的目标地址连续时，调度器借用当前缓冲槽未被读取占用的尾部，将这些字节合并为一次 H2D。缓冲槽剩余空间不足或目标地址不连续时，对应分量按段传输。该选项适用于字节表示已经与目标页一致的 KV。
- 请求进入流水线后会运行到完成。读取或拷贝失败会在该请求的 `Future` 中报告，待在途操作退出后才释放对应的目标占用。失败请求的目标内容需要由调用方重新填充。退出调度器时先排空已提交请求，再释放文件、线程和缓冲。
- 示例中的 `Ascend` 管理独立进程的 CANN 生命周期。嵌入已有 CANN 应用时可传入已初始化的 `Ascend` 对象，在当前线程具有有效设备上下文时打开调度器。

## 用一页 DRAM 缓存原页或校验页

`cached_pages=[7]` 在主机长期缓存一个原页。`parity_pairs=[(3, 7)]` 同样分配一页主机内存，保存两个文件页的逐字节 XOR。源文件必须在调度器打开期间保持不可变，各缓存配置中的页编号互不重叠。两种模式在打开调度器时从文件准备缓存，计时回放单独记录后续读取字节数。

读线程可借用同一块读取中的原页，或借用仍在另一暂存槽中的原页。`anchor_ttl_ms` 默认 50 ms，用于限制跨块复用时间。暂存槽正常循环使用，选择目标槽时尽可能保住当前请求用得上的原页。派发读取时没有可用原页就读文件。原页和校验页按字节运算，可以恢复预排 NZ 页。`ReloadResult` 分别报告 `storage_bytes`、`cached_pages`、`recovered_pages` 和 `host_cache_ns`，`bytes_copied` 仍表示写入设备的总字节数。

安装 NumPy 的环境可以通过 `parity_xor="numpy"` 选择向量化主机 XOR，直接写入目标暂存区。默认的 `"python"` 后端无需额外依赖。

`parity_reuse_staging=True` 将每个原有暂存槽划分为若干可容纳最大传输块的区间。新读取优先使用空闲或最早过期的区间，以便原页在旧区间直接留存供校验恢复。该选项使用同一主机暂存预算，仍保持原有在途暂存槽数量和 `anchor_ttl_ms`。目前需要 `buffer_pages` 至少容纳两个最大传输块才能获得额外留存空间。分段合并若依赖原暂存尾部做 CPU 重排，启用后可用的重排空间会随区间大小调整。

`parity_keep_for_pending=True` 在对端页已于原页到期前入队的情况下延长保留，直至候选请求消费或释放对端页。暂存区仍可在容量不足时覆盖原页并回退到文件读取。读任务无需等待对端到达。

校验页消融沿用现有四个到达条件，可执行 `python -m micro.ablations.parity_cache --help`。当前五方法微测试默认启用校验页 SuperLoad。[端到端回放](../macro/protocol.md)使用 `python -m macro.sharegpt_serving`，逐请求记录存储读取和缓存恢复量。

## 变块大小

SuperLoad 设置 `min_chunk_pages` 后启用递进式分块。高回载量请求从 `chunk_pages` 起步。每接纳一个低回载量请求，后续高回载量读取的块页数向下取整减半，最低为 `min_chunk_pages`。每完成一次高回载量分块读取算一轮。连续两轮都没有接纳新的低回载量请求时，下一块立即用最大值。调度器处理完当前所有回载后，下一批请求也从最大块开始。已经发出的读取继续执行。`short_chunk_pages` 单独设置低回载量请求的块大小，默认沿用 `chunk_pages`。主机缓冲按最大块预分配。

历史回放可继续使用 `first_chunk_pages` 和 `tail_chunk_pages`。它们分别控制高回载量请求的首段，以及当前低回载量请求全部完成 H2D 后的后续块，不能与 `min_chunk_pages` 同时设置。

## 在 HBM 中分发离散页

`device_scatter_library` 是 Ascend 后端的可选路径。对 `submit_scattered`，调度器先将文件读到主机缓冲，再将一批完整页送入预分配的 HBM 缓冲，由 AIV 把各段原样搬到调用方指定的地址。预先按 NZ 排好的页可以直接使用。各段目标地址和长度须按 32 字节对齐，每批支持最多 4,096 段。超出条件的请求块走现有传输路径。

从仓库根目录构建后，把生成的共享库路径传给 `ReloadScheduler`。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S superload/hardware/kernels -B build/scatter -DSOC_VERSION=Ascend910B2 -DCMAKE_BUILD_TYPE=Release
cmake --build build/scatter -j
```

`device_scatter_library="./build/scatter/lib/libsuperload_scatter.so"` 启用该路径。`device_scatter_pages` 限制一次整块搬运的页数，默认 4，并受调度器最大块页数限制。额外 HBM 占用约为该页数乘以页大小，加上 128 KiB 的段描述表。设备分发完成后才发布 HBM 就绪。失败的请求由 `Future` 报告。若已确认在途写入结束，后续请求块可走现有传输路径。若流和设备同步均失败，调度器拒绝后续写入，调用方需要重置设备上下文后再使用目标内存。

使用按页存放、无校验编码的完整 KV 页时，SuperLoad 的 `share_reads=True` 让多个请求共用相同文件页的在途读取或仍在使用的 DRAM 缓冲。再设置 `share_h2d=True` 和 `device_scatter_library` 可启用双目标分发。映射成功时，AIV 直接从 DRAM 写入最终 HBM 地址。映射不可用时走 HBM 暂存。已就绪的两个目标可以合并到一次拷贝，低回载量优先调度照常选择下一项拷贝。 [公开轨迹微测试](../micro/ablations/results/aiv-reuse-bailian-to-c/README.md)

## 用页锁定缓冲传输离散页

`pinned_bounce_pages=N` 给单个写入线程分配最多 N 页的页锁定缓冲，适用于 `submit_scattered`。读取线程继续将数据读入支持 Direct I/O 的普通缓冲。每批完整页做一次连续的主机内存拷贝，随后逐段传入各自的 HBM 目标地址。默认值 0 表示使用原路径。对照不同传输路径时，将 `min(N, 最大传输块页数) × geometry.page_bytes` 计入主机缓冲预算。
