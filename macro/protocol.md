# vLLM-Ascend KV 回载插件

SuperLoad 通过 vLLM V1 的外部 KV 连接器装载对话前缀。插件使用一张昇腾 NPU、一组标准注意力 KV、连续的 K/V 张量平面和单进程文件写入。对照脚本使用 vLLM 与 vLLM-Ascend 0.23.0、Qwen2.5-3B-Instruct 和 128-token KV 块。 [vLLM V1 连接器](https://docs.vllm.ai/en/stable/api/vllm/distributed/kv_transfer/kv_connector/v1/base/) · [vLLM-Ascend 发行记录](https://github.com/vllm-project/vllm-ascend/releases)

种子阶段运行完整 prefill，将模型实际生成的 K/V 按 vLLM block 打包到一个 page-first 文件。回放阶段按提示的 token 前缀匹配缓存，从文件读取并分散写入 vLLM 已分配的 HBM block。所有平面拷贝完成后上报 `finished_recving`，引擎随后执行剩余的 prefill 和 decode。

## 变长输出的端到端对照

从 ShareGPT 文件头部顺序读取指定数量的会话，纳入其中全部用户轮次。每轮输入由该轮用户消息和轨迹中此前的对话组成。会话到达采用固定随机种子的泊松过程，同一会话下一轮在前一轮返回后等待设定的思考时间再发出。ShareGPT 提供对话文本，会话到达时间和思考时间由回放器生成。

测量中的每条请求使用同一输出上限，遇到模型结束符可提前返回。总上下文超过引擎上限时，按设定上限截取提示并记录截断量。首轮及历史不足一个完整页的请求按实际命中情况运行。种子阶段只将轨迹中已经出现的历史前缀写入文件，后续用户输入仍由引擎处理。回放使用只读快照，后续轮次仍引用轨迹中的历史文本。

| 方法 | 连接器中的实现 | 主机暂存空间 |
| --- | --- | --- |
| FIFO | 按提交顺序完成整请求，每次最多读 2 页 | 3 × 28 页 |
| Round Robin | 读侧在 2 页分块边界轮转 | 3 × 28 页 |
| Bidaw Disk-HRRN | 按等待时间与回载块数之比选择下一请求 | 1 × 84 页 |
| Strata I/O | FIFO 服务整请求，合并 page-first 文件中的相邻范围 | 1 × 84 页 |
| Libra | 请求内按 4 页分段，用双缓冲重叠读取与拷贝 | 2 × 42 页 |
| SuperLoad | 读和 H2D 优先推进低回载量请求，高回载量用递进分块，暂存区保留校验恢复所需原页 | 3 × 28 页 |

所有方法共用模型、请求计划、Direct I/O、84 页主机暂存空间和等容量缓存。校验页候选由快照中每个前缀的相邻页生成，再按文件位置均匀采样。SuperLoad 缓存 XOR，其他策略缓存这些配对的第二页。冷启动、短回载、中等回载和高回载按实际匹配的历史前缀大小统计。记录整体首 token P95、分组首 token P95、请求完成 P95、每输出 token 延迟 P95、请求和生成吞吐，以及实际输出长度分布。

从仓库根目录生成计划。装载 CANN 环境后，在各次 `seed` 和负载启动前检查进程和设备占用。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_BATCH_INVARIANT=0
work=runs/vllm/sharegpt-progressive
python3 -m macro.sharegpt_serving plan --work "$work" --sessions 64 --max-output 256
python3 -m macro.sharegpt_serving seed --work "$work"
for method in superload bidaw chunk-rr fifo libra strata-io; do
  python3 -m macro.sharegpt_serving "$method" --work "$work" --max-num-seqs 64 --decode-graph --repeat 1
done
python3 -m macro.sharegpt_serving audit --work "$work"
```

`public-serving-plan.json` 保存请求、会话和快照统计，不包含输入 token ID。各策略的 JSON 保存逐请求时延和输出摘要，`*-loads.jsonl` 保存连接器完成事件及校验页结果。

引擎对照可用 `--max-num-seqs` 设置最大并发序列数，用 `--decode-graph` 启用昇腾的解码图，预填充仍走常规执行。用 `--label` 区分同目录下的配置。ShareGPT 回放中的 SuperLoad 默认将高回载量读取从 8 页递减到 2 页，低回载量读取用 6 页块。用 `--chunk-pages`、`--min-chunk-pages` 和 `--short-chunk-pages` 调整这些值。跨策略比较应使用相同的引擎参数。

## 引擎配置

连接器使用 `chunk_pages` 和 `min_chunk_pages` 设置递进式分块的上界和下界。每接纳一个低回载量请求，后续高回载量读取的块大小就减半，最低降到下界。连续两轮没有新低回载量请求时，下一块恢复到上界。具体触发条件见 [回载库](../docs/library.md#变块大小)。

在已安装 SuperLoad 的 vLLM-Ascend 进程中，可将下列 JSON 传给 `--kv-transfer-config`，或作为 Python `KVTransferConfig` 的参数。路径指向种子阶段生成的目录。对照模式把 `policy` 设为 `fifo`，其余参数保持一致。

```json
{
  "kv_connector": "SuperLoadConnector",
  "kv_connector_module_path": "superload.integrations.vllm_ascend",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "path": "/absolute/path/to/prefix-store",
    "mode": "load",
    "io": "direct",
    "policy": "superload",
    "chunk_pages": 2,
    "short_pages": 6
  }
}
```
