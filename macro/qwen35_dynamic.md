# Qwen3.5-35B-A3B 动态前缀实验复现

目标是把前缀覆盖、写入代价、回载正确性和端到端时延分别量出来。[实测结果与脱敏记录](results/qwen35-dynamic-2026-12-13/README.md)包含各服务的启动参数、配置、版本和哈希。实验使用独占的双卡 910B2，模型为 BF16、TP2、纯文本、eager，保留 HMA 和 APC。服务与客户端使用不同的 Python 环境，避免同名的研究包和插件包互相覆盖。

## 准备数据

在研究仓根目录执行，客户端需安装 `aiohttp` 和 `requests`。固定[百炼匿名轨迹](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/tree/5f7439c51ec248a0c585f7d90a41a6f57773b912)版本，使用 LFS 实体文件。脚本会核对 SHA-256。

```bash
curl -fL https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/5f7439c51ec248a0c585f7d90a41a6f57773b912/qwen_traceA_blksz_16.jsonl -o trace.jsonl
python -m macro.qwen35_dynamic_plan trace.jsonl --plan dynamic-plan.json > projection.json
```

前 672 条按时间排序，沿用前 129 条作为预热的划分。预留 16 token 解码后，超过 12,288 的三条预热记录 2、32、127 跳过。按每个 16-token 块的匿名哈希确定性生成合成 ID，相同哈希在各请求中映射相同。保留输入长度与完整块的前缀关系，无法恢复原文。离线推算按顺序匹配从第一个块到目标边界的所有哈希，匹配后才写入。静态策略只在预热期写入，动态策略继续处理余下 543 条。每请求至多写入一个末端状态，每卡容量独立，不能容纳就跳过。推算不考虑并发、写入确认、引擎分批和本地命中，无法预测耗时。

## 启动与回放

实验服务仅监听 127.0.0.1，临时设置 `VLLM_SERVER_DEV_MODE=1`，严禁对外暴露开发接口。按[双卡配置](https://github.com/vLLM-HUST/SuperLoad/blob/8ad5598067bcb603b5fe81dc793d523e606c2053/docs/qwen35-tp2.md)运行。使用 [identity.json](results/qwen35-dynamic-2026-12-13/identity.json) 中的 `serve_args` 和对应的 `configs`，路径占位符改成绝对路径。同名占位符表示相同目录。将 `stats_path` 改成以实验名结尾的绝对路径，例如 `/tmp/trial/fine`。每次启动使用新日志和新进程，停止上个实例后再启动下个。每个服务只执行下表的一行。

| 实验名 | 代码、分片和用途 | 客户端 |
| --- | --- | --- |
| fine | 0.5.0 插件，空库，短提示按 128 边界写入 | `python -m macro.qwen35_dynamic_replay --out fine.jsonl` |
| coarse | 0.5.0 插件，新空库，按完整 2,048 边界写入 | `python -m macro.qwen35_dynamic_replay --out coarse.jsonl` |
| restart | 研究仓连接器，重开 fine 库，关闭写入，逐段读回校验 | `python -m macro.qwen35_dynamic_replay --restart --out restart.jsonl` |
| confirm | 0.5.0 插件，独立空库，串行扩展和同输入恢复 | 见下文 |
| paired | 0.5.0 插件，重开 fine 库，关闭写入和读回校验 | `python -m macro.qwen35_dynamic_replay --paired --out paired.jsonl` |
| selective | 0.5.1 插件，新空库，128 边界，`admission=second_touch` | `python -m macro.qwen35_dynamic_replay --out selective.jsonl` |

- 插件服务使用 `VLLM_HUST_SUPERLOAD_ENABLE=1`，研究仓服务在独立环境使用 `kv_connector_module_path=superload.integrations.hybrid_vllm`。使用 `--no-async-scheduling` 及 `--scheduler-cls superload.integrations.hybrid_scheduler.SuperLoadHybridScheduler`。各卡 Direct I/O 读取、一个读取线程、关闭主机页缓存和放行窗口。动态写入通过普通文件接口同步落盘。
- fine、coarse、selective 各用 8 GiB/卡的数据文件预算。分别保留运行后的 `dynamic-index.json`，复制为 `fine-index.json`、`coarse-index.json`、`selective-index.json`。restart 与 paired 结束后将磁盘索引和保存的 fine 索引做字节级比较。只在受信任目录留存状态。
- 三个写入服务按顺序运行预热、加盐对照一、首轮无盐、重复无盐、加盐对照二。每波同时提交 8 条，预热尾波 6 条，波间等待完成并请求清空本地 APC。每条预热生成 1 个 token。计时取记录 129–160，每条贪心解码 16 个 token，忽略 EOS。加盐对照使用同一服务和输入绕过外部读写，无盐请求保留真实写入耗时。串行启动可能伴随编译、调度及系统状态变化。未按原始到达间隔和输出长度回放。
- paired 在同一服务中各预热一轮加盐和回载，随后计时两遍加盐、两遍回载，顺序为加盐、回载、回载、加盐。汇总按总输出 token 数除以总波次耗时。首 token 时间从发起请求计至收到首个非空 ID，P95 取最近秩。各请求的写入或 HBM 就绪时间取两个 rank 中较大者，再计算 P95。写入事件从 NPU 同步后开始，包含 D2H、写文件及 fsync，不含调度器发布索引的开销。

## 串行校验与审计

confirm 沿用[前一轮 ShareGPT 计划](qwen35.md)的首批窗口。将上次的 `plan.json` 放在客户端，配置 `verify_load=true`。每次先清本地 APC，四组分别写入、加盐完整计算更长输入、无盐恢复更长输入，最后回放四条原始输入。每条输出 8 个 token。将统计文件与客户端文件置于同一目录。

```bash
python -m macro.qwen35_dynamic_control control.json --root . --plan plan.json > control_summary.json
python -m macro.qwen35_dynamic_results measurements.json --export . --plan dynamic-plan.json > summary.json
```

公开记录仅含输入和输出摘要、时间、请求标识、存储及读写元数据。请勿上传原始输入计划、串行客户端原始 token、模型文件或 KV 分片。无需模型和卡即可从归档重新计算以下两个摘要。

```bash
dir=macro/results/qwen35-dynamic-2026-12-13
python -m macro.qwen35_dynamic_results "$dir/measurements.json" > summary.json
python -m macro.qwen35_dynamic_control "$dir/control.json" > control_summary.json
```
