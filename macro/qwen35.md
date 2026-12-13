# 双卡 Qwen3.5 前缀回放

本实验测量预先存在的前缀快照。需要 Linux、两张昇腾 910B2、vLLM / vLLM-Ascend 0.23、CANN、aiohttp、transformers 和 ShareGPT 文本。服务和客户端可在不同 Python 环境运行。研究仓与插件仓都使用 `superload` 包名，避免在同一环境混装。下列客户端命令从研究仓根目录执行，模型目录与服务名须和服务匹配。

## 生成输入

```bash
python -m macro.qwen35_replay plan --model /models/Qwen3.5-35B-A3B \
  --dataset /path/to/ShareGPT_V3_unfiltered_cleaned_split.json --plan plan.json
```

默认 7 轮，每轮四条。每轮提交两个 6,144-token 前缀和两个 2,048-token 前缀，每条实际输入在前缀后追加 64 个 token，生成 16 个 token。首块唯一，避免测量时被本地缓存提前满足。计划包含真实文本的 token ID，仅保留在本地。

## 运行服务

沿用[插件仓的双卡命令](https://github.com/vLLM-HUST/SuperLoad/blob/7f4f6b8d32b2d4ea4d0a65b74748337b13478f6c/docs/qwen35-tp2.md)。服务监听本机 18355，模型别名为 q35。原生对照不指定 KV transfer 配置。执行第一组后保持同一个原生服务并复用输入测量显存命中。

```bash
python -m macro.qwen35_replay run --out base.jsonl
python -m macro.qwen35_replay run --out warm.jsonl
```

停止原生服务。启动插件 seed 服务，在空目录逐条写入。客户端只提交对齐前缀，等待服务响应后再提交下一条。

```bash
python -m macro.qwen35_replay seed --out seed.jsonl
```

停止 seed 服务。下面每行启动独立的 load 服务，`stats_path` 设为输出文件去掉 `.jsonl` 后的绝对路径。每行结束后关闭服务再运行下一行。使用新输出目录，避免 worker 文件追加旧数据。所有服务保持相同模型、调度、TP 和缓存布局。

| 输出名 | 入口 | 配置 |
| --- | --- | --- |
| fifo | 插件 | Direct I/O，FIFO 固定 2 页 |
| sl | 插件 | Direct I/O，SuperLoad 2/8/28 页 |
| buffered | 插件 | Buffered I/O，SuperLoad 2/8/28 页，在首轮前顺序读取两个 kv.bin 文件到系统页缓存 |
| verify | 研究仓 | Direct I/O，SuperLoad，开启 verify_load，串行验证，不计时 |
| sl2 | 插件 | Direct I/O，SuperLoad 2/8/28 页 |
| fifo2 | 插件 | Direct I/O，FIFO 固定 2 页 |

```bash
# 在各自的独立服务就绪后执行对应命令
python -m macro.qwen35_replay run --out fifo.jsonl
python -m macro.qwen35_replay run --out sl.jsonl
cat /path/to/store/tp2-rank{0,1}/kv.bin >/dev/null
python -m macro.qwen35_replay run --out buffered.jsonl
python -m macro.qwen35_replay verify --out verify.jsonl
python -m macro.qwen35_replay run --out sl2.jsonl
python -m macro.qwen35_replay run --out fifo2.jsonl
```

使用研究仓的显式入口时，确保服务导入的是研究仓源码。在 KV transfer 配置顶层加入 `"kv_connector_module_path": "superload.integrations.hybrid_vllm"`，连接器名称仍为 `SuperLoadHybridConnector`。验证模式在 `kv_connector_extra_config` 里加 `"verify_load": true`。每对请求先用独立的 cache_salt 计算完整预填充，再不带盐值做一次恢复。读回校验只比较有效载荷，跳过对齐填充。两个 rank 必须都有验证记录。

## 复算

```bash
python -m macro.qwen35_results measurements.json --export . >summary.json
python -m macro.qwen35_results measurements.json
```

复算器针对上表完整协议检查请求顺序、输入摘要、长度、两卡对应关系、实际字节、输出预算和预热排除。导出将输出 token ID 替换为首 token 和完整序列的 SHA-256。每个 token 按小端无符号 32 位整数编码。串行验证保留全部 28 对，并发每次计时 24 条。

[双卡实测](results/qwen35-tp2-2026-12-13/README.md)
