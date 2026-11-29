# vLLM-Ascend 变块大小对照

在单张昇腾 910B2 上运行 Qwen2.5-3B-Instruct，通过 vLLM-Ascend 0.23.0 的连接器读取 Longhorn ext4 上的 KV 文件。沿用已有 ShareGPT 计划和模型生成的前缀 KV，每轮包含 8 条会话续接，回载 576 MiB，每条生成 16 个 token。低回载量为 9–27 MiB，高回载量为 144–180 MiB。四种配置均使用 Direct I/O、相同的到达计划和三个主机缓冲，缓冲总预算均为 378 MiB。

每种配置启动两次，交换配置执行顺序，每次预热一轮、计时三轮。顺序为 FIFO、固定 2 页、固定 8 页、变块、变块、固定 8 页、固定 2 页、FIFO。每种配置共 48 个计时请求，四种配置合计 192 个。每次启动前检查服务进程和 `npu-smi info`。

## 分块配置

每个 KV 页为 4.5 MiB。变块配置对高回载量请求使用 2 页首段、8 页主体和 28 页后续块，分别为 9、36、126 MiB。调度器从空闲转为忙碌后，至少一个低回载量请求完成全部 H2D，且当前已接纳的低回载量请求全部完成，才使用 28 页块。新接纳的低回载量请求会使高回载量请求恢复 8 页主体块，已提交的块继续执行。低回载量请求按主体大小分块。

固定 2 页配置对应此前的回载粒度。固定 8 页配置与变块配置使用相同的主体大小，用于衡量首段和完成后切换的组合效果。三个对照均显式指定 `buffer_pages=28`，对齐主机缓冲预算。

## 结果

P95 按各配置六轮合并后的逐请求记录使用最近秩法计算。低回载量组共 30 个样本，高回载量组共 18 个样本。生成吞吐按六轮输出 token 总数除以累计运行时间计算。

| 配置 | 低回载量首 token P95（ms） | 高回载量首 token P95（ms） | 生成吞吐（token/s） |
| --- | ---: | ---: | ---: |
| FIFO，固定 2 页 | 1678.01 | 1610.94 | 44.43 |
| SuperLoad，固定 2 页 | 563.46 | 1604.67 | 47.23 |
| SuperLoad，固定 8 页 | 585.20 | 1379.53 | 52.07 |
| SuperLoad，变块 2/8/28 页 | 523.45 | 1609.10 | 49.59 |

相比固定 2 页，变块配置的低回载量首 token P95 下降 7.1%，生成吞吐提高 5.0%，高回载量首 token P95 增加 0.3%。相比固定 8 页，低回载量首 token P95 下降 10.6%，高回载量首 token P95 增加 16.6%，生成吞吐下降 4.8%。这组参数呈现低回载量延迟与整体效率的取舍。

192 个计时请求的命中 token 数和回载字节数均与计划一致，输出 token 序列均与种子阶段完整 prefill 的结果一致。[汇总与逐轮数据](summary.json)保留各配置指标、逐请求中位数和变化比例。[原始测量包](measurements.zip)包含公开请求计划、种子输出指纹、KV 清单、八次启动的逐请求结果和连接器完成记录。

## 离线核算

从仓库根目录解包并调用已有比较入口。将两处 `variable` 标签替换为 `fixed` 或 `fixed8`，可核算相应的固定块配置。

```bash
python3 -m zipfile -e report/results/vllm-variable-2026-11-30/measurements.zip runs/variable-audit
python3 -m experiments.vllm_ascend compare --work runs/variable-audit \
  --fifo-label fifo --fifo-label fifo-reverse \
  --superload-label variable --superload-label variable-reverse
```

## 真机复跑

按[服务端实验说明](../../../docs/vllm-ascend.md)准备同一模型和 ShareGPT 数据集。将原始测量包中的 `plan.json` 作为 `seed --published-plan` 的参数，可核对重建的八条请求。完成种子 KV 生成后，每次检查服务进程和 NPU 空闲状态，再在同一工作目录执行以下配置。重复反序运行时使用带 `-reverse` 的标签。

```bash
python3 -m experiments.vllm_ascend fifo --model "$model" --work "$work" \
  --label fifo --chunk-pages 2 --buffer-pages 28 --repeat 3
python3 -m experiments.vllm_ascend superload --model "$model" --work "$work" \
  --label fixed --chunk-pages 2 --buffer-pages 28 --repeat 3
python3 -m experiments.vllm_ascend superload --model "$model" --work "$work" \
  --label fixed8 --chunk-pages 8 --buffer-pages 28 --repeat 3
python3 -m experiments.vllm_ascend superload --model "$model" --work "$work" \
  --label variable --chunk-pages 8 --first-chunk-pages 2 --tail-chunk-pages 28 \
  --buffer-pages 28 --repeat 3
```
