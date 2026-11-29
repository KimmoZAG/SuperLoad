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

python3 -m experiments.vllm_ascend seed --model "$model" --dataset "$dataset" --work "$work"
python3 -m experiments.vllm_ascend fifo --model "$model" --work "$work"
python3 -m experiments.vllm_ascend superload --model "$model" --work "$work"
python3 -m experiments.vllm_ascend compare --work "$work"
```

两种策略使用同一 KV 文件、模型、请求输入、到达计划、读写粒度、缓冲池和设备。对照关闭引擎内前缀缓存，每次回放记录连接器实际回载的字节数。FIFO 按提交顺序完成整请求的 KV 回载，SuperLoad 在读取与 H2D 两处推进后到的低回载量请求。

ShareGPT 样本以原始会话文本生成 token 序列。按长度选取 8 条会话，保留指定长度的前缀和一个续接 token，并使用受控到达间隔。客户端通过异步引擎并发提交，计时从提交调用到收到首个非空生成 token。吞吐以整轮生成 token 总数除以从首次提交到全部请求结束的时间计算。引擎连接器另记录回载字节与就绪时间。先热身一轮，再记录默认三轮。

从公开数据集重建时，可给 `seed` 或 `plan` 传入 Release 解包后的 `--published-plan /path/to/plan.json`。入口逐一核对会话 ID、计划到达时间、回载量、前缀和完整提示的 token 序列指纹。`plan` 只需 Python 和相同的 Qwen tokenizer。数据集文件的 SHA-256 记在 Release 附件的 `environment.json` 中。 [ShareGPT 数据集版本](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/blob/d0b3d00ce89feef10007c44035ed3bf2d0992c74/ShareGPT_V3_unfiltered_cleaned_split.json)

`plan.json`、`seed.json`、各策略的测量 JSON 及 `*-loads.jsonl` 位于工作目录。`compare` 核对引擎命中的 token 数、回载字节数和整段 prefill 的输出指纹，并生成 `comparison.json`。可以用 `--label` 为复测批次命名，再用 `--fifo-label` 和 `--superload-label` 汇总多个批次。

```bash
python3 -m experiments.vllm_ascend superload --model "$model" --work "$work" --label superload-reverse
python3 -m experiments.vllm_ascend fifo --model "$model" --work "$work" --label fifo-reverse
python3 -m experiments.vllm_ascend compare --work "$work" \
  --fifo-label fifo --fifo-label fifo-reverse --superload-label superload --superload-label superload-reverse
```

## 昇腾 910B2 实测

环境使用 CANN 9.1.0、vLLM `0fc695f` 和 vLLM-Ascend `5cb98caaa`，KV 文件位于 Longhorn ext4，通过 Direct I/O 读取。每轮为 8 条 ShareGPT 会话续接，输出各 16 个 token。两种顺序各测三轮，合计每种策略 48 个计时请求。低回载量组为 9–27 MiB，高回载量组为 144–180 MiB。每轮合计回载 576 MiB。

| 指标 | FIFO | SuperLoad | 变化 |
| --- | ---: | ---: | ---: |
| 低回载量组首 token P95 | 1,669.73 ms | 574.56 ms | −65.6% |
| 高回载量组首 token P95 | 1,606.05 ms | 1,564.53 ms | −2.6% |
| 生成吞吐 | 46.89 token/s | 47.95 token/s | +2.3% |
| 全部请求首 token P95 | 1,639.44 ms | 1,547.81 ms | −5.6% |

96 个计时请求的命中 token 数和实际回载字节数均与计划一致，输出 token 序列均与完整 prefill 的结果一致。首 token 延迟在异步引擎客户端测得，包含引擎排队、KV 回载和生成首 token 的时间。

### 高回载量请求的逐请求变化

下表比较每条高回载量请求在各策略六轮中的首 token 中位数。变化按原始中位数相减后取两位小数。

| 计划到达 | 回载量 | FIFO 中位数 | SuperLoad 中位数 | 变化 |
| --- | ---: | ---: | ---: | ---: |
| 0 ms（最先到达） | 144 MiB | 523.65 ms | 871.74 ms | **+348.09 ms** |
| 42 ms | 162 MiB | 1,032.24 ms | 1,199.13 ms | +166.89 ms |
| 68 ms | 180 MiB | 1,565.24 ms | 1,543.13 ms | −22.12 ms |

SuperLoad 在高回载量请求仍在途时给后到的低回载量请求提供回载机会。这组回放中，高回载量组 P95 下降 2.6%，其中两条高回载量请求的首 token 中位数增加。 [逐请求图与每轮生成吞吐](https://kimmozag.github.io/SuperLoad/#vllm-ascend)

### 原始数据与离线核算

Release ZIP 收录四次启动的原始逐请求计时、连接器日志、完整 prefill 输出指纹、会话选择清单和环境记录。会话选择清单使用数据集中的 ID 与 token 指纹，可从公开数据集重建输入。 [结果 Release](https://github.com/KimmoZAG/SuperLoad/releases/tag/results-vllm-ascend-910b2-2026-11-29)

```bash
unzip superload-vllm-ascend-910b2-2026-11-29.zip -d runs/vllm/published
python3 -m experiments.vllm_ascend compare --work runs/vllm/published \
  --fifo-label fifo --fifo-label fifo-reverse --superload-label superload --superload-label superload-reverse
```

## 引擎配置

连接器支持 `first_chunk_pages`、`chunk_pages` 和 `tail_chunk_pages`，分别控制高回载量请求的首段、主体和低回载量请求完成后的后续块。默认使用固定的 `chunk_pages`。变块策略等待当前已接纳的低回载量请求全部写入 HBM 后才放大后续块，新接纳的低回载量请求会使其恢复主体大小。具体触发条件见 [回载库](library.md#变块大小)。

在同批 ShareGPT 对照中，2/8/28 页变块配置相对原固定 2 页配置将低回载量首 token P95 从 563.46 ms 降至 523.45 ms，吞吐从 47.23 升至 49.59 token/s。固定 8 页配置的吞吐为 52.07 token/s，高回载量首 token P95 也更低。[四配置结果与原始测量](../report/results/vllm-variable-2026-11-30/README.md)给出完整取舍。

在已有种子 KV 的工作目录中，可用以下命令运行变块大小对照。此模型每个 KV block 为 4.5 MiB，2、8、28 页分别为 9、36、126 MiB。三个主机缓冲共预留 378 MiB。固定块对照也指定 `--buffer-pages 28`，使缓冲预算一致。输出 JSON 保留本次的分块配置。

```bash
python3 -m experiments.vllm_ascend superload --model "$model" --work "$work" \
  --label variable --chunk-pages 8 --first-chunk-pages 2 --tail-chunk-pages 28 --buffer-pages 28
python3 -m experiments.vllm_ascend superload --model "$model" --work "$work" \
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
