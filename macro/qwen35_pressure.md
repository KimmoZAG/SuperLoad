# Qwen3.5 双卡快照页复用与回载调度

本实验验证动态库反复覆盖、调度器与两张卡的日志一致性，并在相同到达组合下比较缓存策略。使用[维护仓插件 1338a3e](https://github.com/vLLM-HUST/SuperLoad/commit/1338a3ed6e87fbfb6cf55f1676f6218521e44cb2)。服务进程导入该插件，客户端和离线复算使用研究仓。两个仓库含同名 Python 包，须检查加载位置。

## 输入

按[百炼动态实验](qwen35_dynamic.md)获取固定的 Trace A。用保留匿名块复用关系的合成输入，不包含真实对话语义。选取记录 129 至 192 中的 8 条长请求，输入长度为 4,598 至 8,050 token。在研究仓根目录准备目录和计划。

```bash
mkdir inputs
python -m macro.qwen35_cost_replay --trace /path/to/qwen_traceA_blksz_16.jsonl --directory inputs
```

使用 Python 3.12、aiohttp、vLLM 0.23 与双卡昇腾运行环境。仅在受信的单客户端开发服务启用重置接口，限制为回环地址。每次从全新的目录运行，不复用已有索引。两组都为 TP2、BF16、eager、同步引擎调度，禁用主机页缓存与 HBM 跨请求复用。每一波前重置本地前缀缓存，成功后才开始计时。每条请求温度为零，忽略 EOS，固定生成 16 个 token。

## 串行校验

使用插件自带 SuperLoadHybridScheduler。加盐预热 1 条，依次对 8 条请求执行加盐重算、首次写入、无盐重放，最后对 4 条输入各追加两次访问。每卡容量 320 MiB，启用 256 MiB 异步写入、LRU、提前回收和 verify_load。每次回载完成后额外读盘并与 HBM 内容逐字节比较。这部分时间不能用于预测正常服务性能。

## 并发对照

使用实验调度器 PressureScheduler，每次从下面 6 组中选择一组。每组独立保留历史、预算、页保护和索引。只在上一组请求、在途读取和待确认写入清空后切换。每卡分片文件总计 1,920 MiB，等分为互不重叠的 320 MiB 区间。送往 worker 时加上区间偏移，写入确认时还原为局部页号。实验目录包含多个局部索引，不能直接用于普通服务或离线整理工具。

| 组名 | 准入 | 淘汰和回收 | 回载成本 |
| --- | --- | --- | --- |
| append | 自适应 | 仅追加 | 按在途页数 |
| sync | 自适应 | 同步 LRU | 按在途页数 |
| demand | 自适应 | 按需异步 LRU | 按在途页数 |
| early | 自适应 | 提前异步 LRU | 按在途页数 |
| queue | 自适应 | 提前异步 LRU | 剩余排队时间和 162 MiB 在途上限 |
| touch | 二次访问 | 同步 LRU | 按在途页数 |

- 异步回收目标为 142 MiB，提前回收低水位为 91 MiB。回收腾出的页可在固定文件中重新分配。所有组在此对照中都用同步写回，单独改变回收和准入条件。
- 每组写入预算为每卡 3,072 MiB，包含初次填充。按收益排序提交回载。所有并发组用相同的 800 MiB/s 成本参数，以覆盖两条请求同时获准和一条重算的条件。串行检查用 400 MiB/s。两者都是估计参数，实际设备带宽须独立测量。
- 加盐预热和对照不计分。四对请求按记录号相邻配对，每对先按正序运行两次，再反序运行一次。之后回访前三对，分别正序和反序运行。每组共 18 波、36 条计分请求。相同一波的 6 个策略按平衡顺序轮换，每组出现在每个位置各 3 次，每种相邻策略的有序组合也各出现 3 次。每波两条请求同时提交，实际调度顺序由引擎决定。
- 全部计分波前后分别用原顺序做一次加盐重算。同一输入按首 token 和全部 16 个 token 的摘要与首轮重算比较。配对耗时差采用后一组减前一组，负值表示后一组更快。报告全部计分波的生成 token 总数除以各波墙钟耗时之和。首 token P95 取请求级最近秩。HBM 就绪 P95 每次先取两卡中较慢的一张。

## 服务和客户端

从对应版本的归档恢复两组配置，补上新目录的绝对路径。服务使用独立工作目录，其中包含已解压的插件 wheel 目录与研究仓的 `macro` 包。避免把研究仓的 `superload` 放到服务导入路径中。将下列命令中的 `run` 指向该工作目录，在研究仓根目录执行。

```bash
run=/path/to/isolated-run
d=macro/diagnostics/qwen35-pressure-20261222
python - "$run" "$d" <<'PY'
import gzip, json, sys
from pathlib import Path

root, archive = map(Path, sys.argv[1:])
data = json.loads(gzip.decompress((archive / "measurements.json.gz").read_bytes()))
for name in ("probe", "pairs"):
    extra = data[name]["config"]
    extra.update(path=str(root / (name + ".store")), stats_path=str(root / name))
    config = dict(kv_connector="SuperLoadHybridConnector", kv_role="kv_both",
                  kv_connector_extra_config=extra)
    with (root / (name + ".cfg")).open("x") as f:
        json.dump(config, f)
PY
```

服务按 identity.json 中的参数启动，串行组使用原插件调度器，并发组替换为 `macro.qwen35_pressure_scheduler.PressureScheduler`。分别追加 `--kv-transfer-config "$(cat "$run/probe.cfg")"` 或对应的 pairs.cfg。每次只运行当前服务的客户端命令。完成后停服，再启动下一组。控制文件和输出文件须属于同一运行目录。

```bash
python -m macro.qwen35_pressure_replay --directory inputs --probe --out "$run/probe.jsonl"
python -m macro.qwen35_pressure_replay --directory inputs --selector "$run/pairs.arm" --out "$run/pairs.jsonl"
python -m macro.qwen35_pressure_results fresh.json.gz --directory inputs --export "$run"
```

复算器核对波次、双卡日志、分区边界、最新完整覆盖区间、回载决策和最终索引。检查基于已记录的读写操作，不能直接观察索引撤销时间或回收任务的全部内部状态。仅串行组开启额外的设备读回校验。
