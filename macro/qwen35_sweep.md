# Qwen3.5 双卡读盘、主机缓存与放行时机的分项测试

沿用[上一轮协议](qwen35.md)的 28 条互异输入和未改写的两份种子快照。双方使用同样的 2/8/28 MiB 分块、三块 28 MiB 暂存、Direct I/O 和单路 H2D。每个 rank 读一个只读分片。实验的代码与数据分开归档。

## 服务

在同一台独占机器上依次启动下表的服务，每次更换独立的统计路径并重启进程。沿用前一轮启动参数，按[插件配置](https://github.com/vLLM-HUST/SuperLoad/blob/0531917/docs/qwen35-tp2.md)修改 `kv_connector_extra_config`。在隔离的本机测试时设置 `VLLM_SERVER_DEV_MODE=1`，只监听 `127.0.0.1`。这会启用开发接口，勿用在生产环境。每一趟提交前执行 `POST /reset_prefix_cache`，只清理 vLLM 本地 APC。接口本身无法证明清理成功，复算时逐条检查双卡事件。

| 服务 | 实现 | read_workers | host_cache_mib | release_window_ms | 顺序 |
| --- | --- | ---: | ---: | ---: | --- |
| base | 插件 0.3.0 | 默认 1 | 无 | 无 | c4 r4 c8 r8 t1 t2 s4 s8 st |
| io3 | 插件 0.4.0 | 3 | 0 | 0 | c4 r4 c8 r8 t1 t2 |
| hot | 插件 0.4.0 | 3 | 2048 | 0 | c4 r4 h4 c8 r8 t1 t2 |
| gate | 插件 0.4.0 | 3 | 2048 | 50 | c4 r4 h4 c8 r8 t1 t2 |
| audit | 研究仓源码 | 3 | 2048 | 50 | c8 r8 verify |

旧插件不传三个新字段。audit 使用研究仓显式模块路径，开启 `verify_load=true`，禁用已安装插件。每趟都含 4 条预热、24 条计时请求，除独立校验外同时发出一组请求，等全部完成后再发下一组。四并发合并 base 和 io3 的 c4、r4，hot 和 gate 的 r4、h4。后两组的 c4 负责填充缓存，独立报告。八并发只合并 c8、r8。t1 和 t2 将 24 条计时请求按计划到达时刻提交，引擎同时最多 8 条序列。所有方案等量生成，所有慢轮保留。服务间按固定顺序测试，结果可能受存储和系统负载波动影响。

## 客户端

在研究仓目录生成到达计划。每次在对应服务就绪后，将上表的一整行运行顺序传给函数。例如运行 base 后，停止服务再切换到 io3。

```bash
python -m macro.qwen35_sweep >arrivals.json
replay_passes() {
    local name="$1" label mode
    shift
    for label in "$@"; do
        mode=run
        flags=()
        case "$label" in
            *8) flags+=(--merge-pairs) ;;
            t1|t2|st) flags+=(--arrivals arrivals.json) ;;
            verify) mode=verify ;;
        esac
        case "$label" in s*) flags+=(--salted) ;; esac
        python -m macro.qwen35_replay "$mode" --reset-apc "${flags[@]}" \
            --plan plan.json --out "$name-$label.jsonl" || return 1
    done
}
replay_passes base c4 r4 c8 r8 t1 t2 s4 s8 st
```

s4、s8 和 st 使用独立 salt，强制绕过本地和外部前缀，作为同计划完整预填充参考。verify 每条先串行运行加盐参考，再运行无盐恢复。audit 的 c8 验证冷读，r8 和 verify 验证主机命中。回读服务的延迟不参加性能汇总。

## 复算与适用范围

```bash
# 原始日志在本机时导出脱敏记录，目录中需要所有服务的客户端及 rank0、rank1 日志
python -m macro.qwen35_sweep measurements.json --export ./logs >summary.json
# 已有脱敏记录时
python -m macro.qwen35_sweep measurements.json
```

复算时检查多趟请求身份、块数、时间、两卡回载量、命中页数、缺页读量和读回标记。输出仅保留首 token 和完整序列的 SHA-256。每个 rank 的 `ready_ms` 以本地提交为起点，取两卡较大值作为 HBM 就绪延迟。放行统计还包含本地轮询等待。客户端 TTFT 从实际发起 HTTP 请求算起。P95 取排序后第 `ceil(0.95 × 样本数)` 项。

`offsets()` 使用[百炼归档](results/deepseek-v2-lite+bailian-to-c/README.md)中 trace-129 至 trace-152 的计划到达偏移。此处保留 ShareGPT 输入、固定 16-token 输出及人为安排的前缀命中。单独的 `coverage()` 读取同一归档的 `public-serving-plan.json`，按原计划前 129 条预热能覆盖的连续 128-token 页数计算 2,048-token 对齐上界。它假设每个可用边界都有终态快照，未计入新写入、动态淘汰或原生 APC 的竞争。该计算只描述公开计划的静态覆盖范围。

## 首 token 的前两名分差

先归档以上五个服务的日志。保持 audit 服务运行，记下两份统计文件的行数，再执行 `python -m macro.qwen35_margins --plan plan.json --out margins.jsonl`。该附加检查以单 token 生成和 `logprobs=5` 单独运行，不参与性能计时。对第 31、5624 号记录依次测试串行、原四并发窗口和相邻两个窗口合并的八并发。在每一种到达条件下先做加盐完整预填充，再做主机缓存复用，两次分别重置 APC。

将客户端六行记录按顺序作为 `clients`，两个 rank 的新增记录各作为一个数组，按 rank 排列为 `workers`，共同写入 `probes.json`。与 `measurements.json` 放在同一目录，执行 `python -m macro.qwen35_margins --audit 目录`。分差按第一名减第二名的对数概率计算，零表示返回的两者分数相同。该检查会改变输出长度、响应格式和批次调度，只能帮助定位差异。
