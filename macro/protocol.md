# vLLM-Ascend KV 回载插件

SuperLoad 通过 vLLM V1 的外部 KV 连接器装载对话前缀。插件使用一张昇腾 NPU、一组标准注意力 KV、连续的 K/V 张量平面和单进程文件写入。对照脚本使用 vLLM 与 vLLM-Ascend 0.23.0、Qwen2.5-3B-Instruct 和 128-token KV 块。 [vLLM V1 连接器](https://docs.vllm.ai/en/stable/api/vllm/distributed/kv_transfer/kv_connector/v1/base/) · [vLLM-Ascend 发行记录](https://github.com/vllm-project/vllm-ascend/releases)

种子阶段运行完整 prefill，将模型实际生成的 K/V 按 vLLM block 打包到一个 page-first 文件。回放阶段按提示的 token 前缀匹配缓存，从文件读取并分散写入 vLLM 已分配的 HBM block。所有平面拷贝完成后上报 `finished_recving`，引擎随后执行剩余的 prefill 和 decode。

## 同后端对照

在已有 vLLM-Ascend 的容器中安装当前工作树，选择支持 Direct I/O 的存储目录。从仓库根目录分别启动三个阶段。

```bash
python3 -m pip install --no-deps .
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn
model=/models/Qwen2.5-3B-Instruct
dataset=/models/datasets/ShareGPT/ShareGPT_V3_unfiltered_cleaned_split.json
work=runs/vllm/sharegpt

python3 -m macro.vllm_ascend seed --model "$model" --dataset "$dataset" --work "$work"
python3 -m macro.vllm_ascend fifo --model "$model" --work "$work"
python3 -m macro.vllm_ascend superload --model "$model" --work "$work"
python3 -m macro.vllm_ascend compare --work "$work"
```

两种策略使用同一 KV 文件、模型、请求输入、到达计划、读写粒度、缓冲池和设备。对照关闭引擎内前缀缓存，每次回放记录连接器实际回载的字节数。FIFO 按提交顺序完成整请求的 KV 回载，SuperLoad 在读取与 H2D 两处推进后到的低回载量请求。

ShareGPT 样本以原始会话文本生成 token 序列。按长度选取 8 条会话，保留指定长度的前缀和一个续接 token，并使用受控到达间隔。客户端通过异步引擎并发提交，计时从提交调用到收到首个非空生成 token。吞吐以整轮生成 token 总数除以从首次提交到全部请求结束的时间计算。引擎连接器另记录回载字节与就绪时间。先热身一轮，再记录默认三轮。

从公开数据集重建时，可给 `seed` 或 `plan` 传入 Release 解包后的 `--published-plan /path/to/plan.json`。入口逐一核对会话 ID、计划到达时间、回载量、前缀和完整提示的 token 序列指纹。`plan` 只需 Python 和相同的 Qwen tokenizer。数据集文件的 SHA-256 记在 Release 附件的 `environment.json` 中。 [ShareGPT 数据集版本](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/blob/d0b3d00ce89feef10007c44035ed3bf2d0992c74/ShareGPT_V3_unfiltered_cleaned_split.json)

`plan.json`、`seed.json`、各策略的测量 JSON 及 `*-loads.jsonl` 位于工作目录。`compare` 核对引擎命中的 token 数、回载字节数和整段 prefill 的输出指纹，并生成 `comparison.json`。可以用 `--label` 为复测批次命名，再用 `--fifo-label` 和 `--superload-label` 汇总多个批次。

```bash
python3 -m macro.vllm_ascend superload --model "$model" --work "$work" --label superload-reverse
python3 -m macro.vllm_ascend fifo --model "$model" --work "$work" --label fifo-reverse
python3 -m macro.vllm_ascend compare --work "$work" \
  --fifo-label fifo --fifo-label fifo-reverse --superload-label superload --superload-label superload-reverse
```

## 昇腾 910B2 实测

### 六种回载策略的 16-token 端到端对照

FIFO、Round Robin、Bidaw Disk-HRRN、Strata I/O、Libra 和 SuperLoad 在同一批次回放同一份 ShareGPT 请求计划。每条请求生成 16 个 token，每种方法计时六轮。Round Robin 在读取端按块轮转，H2D 按读取完成顺序拷贝，与 FIFO 和 SuperLoad 同用 9 MiB 分块。[统一结果、原始测量与复跑命令](results/vllm-six-methods-16-token-2026-12-03/README.md)

### 六种回载机制的首 token 对照

每个请求生成一个 token 后结束。六种方法复用前述模型、八条请求的到达计划、page-first KV 文件、Direct I/O 和设备拷贝接口。一个 KV 页含 128 个 token，占 4.5 MiB。六种方法均分配 378 MiB 主机暂存空间，三种论文机制按单机昇腾回载路径实现。

| 方法 | 连接器中的实现 | 主机缓冲 |
| --- | --- | --- |
| FIFO | 按到达顺序完成整请求，每次读 2 页 | 3 × 28 页 |
| Round Robin | 每次最多读 2 页，在读块边界轮转请求，H2D 按读取完成顺序拷贝 | 3 × 28 页 |
| Bidaw Disk-HRRN | 按等待时间与回载块数之比选择下一请求，本组请求均可一次读入 | 1 × 84 页 |
| Strata I/O | FIFO 服务整请求，合并 page-first 文件中的相邻范围 | 1 × 84 页 |
| Libra | 请求内按 4 页（18 MiB）分段，用双缓冲重叠读取与拷贝 | 2 × 42 页 |
| SuperLoad | 每次最多传输 2 页，在读、拷贝两阶段优先派发低回载量请求 | 3 × 28 页 |

[六方法结果与复跑命令](results/vllm-six-methods-1-token-2026-12-03/README.md) · [历史五方法首 token 数据与四方法输出诊断](results/vllm-connectors-2026-12-01/README.md)

## 引擎配置

连接器支持 `first_chunk_pages`、`chunk_pages` 和 `tail_chunk_pages`，分别控制高回载量请求的首段、主体和低回载量请求完成后的后续块。默认使用固定的 `chunk_pages`。变块策略等待当前已接纳的低回载量请求全部写入 HBM 后才放大后续块，新接纳的低回载量请求会使其恢复主体大小。具体触发条件见 [回载库](../docs/library.md#变块大小)。

在同批 ShareGPT 对照中，2/8/28 页变块配置相对原固定 2 页配置将低回载量首 token P95 从 563.46 ms 降至 523.45 ms，吞吐从 47.23 升至 49.59 token/s。固定 8 页配置的吞吐为 52.07 token/s，高回载量首 token P95 也更低。[四配置结果与原始测量](results/vllm-variable-2026-11-30/README.md)给出完整取舍。

在已有种子 KV 的工作目录中，可用以下命令运行变块大小对照。此模型每个 KV block 为 4.5 MiB，2、8、28 页分别为 9、36、126 MiB。三个主机缓冲共预留 378 MiB。固定块对照也指定 `--buffer-pages 28`，使缓冲预算一致。输出 JSON 保留本次的分块配置。

```bash
python3 -m macro.vllm_ascend superload --model "$model" --work "$work" \
  --label variable --chunk-pages 8 --first-chunk-pages 2 --tail-chunk-pages 28 --buffer-pages 28
python3 -m macro.vllm_ascend superload --model "$model" --work "$work" \
  --label fixed --chunk-pages 2 --buffer-pages 28
```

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
