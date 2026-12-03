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
- 请求进入流水线后会运行到完成。读取或拷贝失败会在该请求的 `Future` 中报告，待在途操作退出后才释放对应的目标占用。失败请求的目标内容需要由调用方重新填充。退出调度器时先排空已提交请求，再释放文件、线程和缓冲。
- 示例中的 `Ascend` 管理独立进程的 CANN 生命周期。嵌入已有 CANN 应用时可传入已初始化的 `Ascend` 对象，在当前线程具有有效设备上下文时打开调度器。

## 变块大小

`chunk_pages` 设置主体块页数。可选的 `first_chunk_pages` 和 `tail_chunk_pages` 分别设置高回载量请求的首段和低回载量请求完成后的后续块页数，两者默认沿用 `chunk_pages`。可选的 `short_chunk_pages` 单独设置低回载量请求的块页数，默认沿用 `chunk_pages`。

调度器从空闲转为忙碌后，至少一个低回载量请求成功完成全部 H2D，且当前已接纳的低回载量请求全部完成，才允许高回载量请求使用 `tail_chunk_pages`。新接纳的低回载量请求会使后续高回载量读取恢复主体块大小，已经提交的块继续执行。全部请求结束后重置这一完成状态。主机缓冲按最大块预分配，块大小在提交读取时确定。
