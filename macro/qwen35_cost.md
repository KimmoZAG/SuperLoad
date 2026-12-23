# 双卡 Qwen3.5 回载成本交叉实验

本实验只改变同一份只读前缀库的读取决策。写入性能和四系统端到端对比另行测量。参见[脱敏记录与结果](diagnostics/qwen35-reload-cost-20261218/README.md)。

## 运行环境

参照[插件的双卡指南](https://github.com/vLLM-HUST/SuperLoad/blob/ab8b6e92fc43fdc591a1e24ec908f5156983bd12/docs/qwen35-tp2.md)和[成本选项](https://github.com/vLLM-HUST/SuperLoad/blob/ab8b6e92fc43fdc591a1e24ec908f5156983bd12/docs/qwen35-reload-cost.md)。客户端使用研究仓及 aiohttp。服务环境仅安装对应版本的插件。两个仓的 Python 包同名。请让服务从 wheel 导入 `superload`，避免研究源码覆盖它。

使用同一个本机私有端点，按下表顺序启动三个独立进程。仅测试时设置 `VLLM_SERVER_DEV_MODE=1` 并监听 127.0.0.1。启用这个开关会开放开发接口。保持双卡独占，使用 `VLLM_HUST_SUPERLOAD_ENABLE=1`、`VLLM_WORKER_MULTIPROC_METHOD=spawn`、`OMP_NUM_THREADS=4`、`HCCL_OP_EXPANSION_MODE=AIV`。模型、软件提交、各进程的 `serve_args` 和 `configs` 见[运行标识](diagnostics/qwen35-reload-cost-20261218/identity.json)。按公共参数启动 `vllm serve`，将对应配置的 JSON 字符串传给 `--kv-transfer-config`。

把 `<store>` 指向同一初始空目录，三个 `stats_path` 改为同一输出目录下以服务名结尾的绝对路径。所有日志都使用新文件。停止前一服务后再启动下一个。

| 服务名 | 实现 | 工作 |
| --- | --- | --- |
| populate | 0.5.1 正式插件 | 预热和首次写入，158 条输入，每条生成一个 token |
| trial | 0.6.0 插件和仅限本机的实验子类 | 跨四条路径交叉计时，写回和读回校验均关闭 |
| confirm | 0.6.0 正式插件 | 无实验子类，保持只读，打开逐段 HBM 读回校验 |

trial 环境只需将本仓 `macro/qwen35_cost_connector.py` 放在独立目录下的 `macro/` 内，并把这个独立目录加入服务的 `PYTHONPATH`。这个子类允许用请求指定两个对照条件，不能用于生产。成本路径直接调用插件原有计算，生产插件不接受实验覆盖。confirm 重新使用注册的 `SuperLoadHybridConnector`，无需该目录。

## 输入与回放

客户端从研究仓根目录操作。先按[百炼轨迹准备方法](qwen35_dynamic.md)获取固定版 `trace.jsonl`。预热记录 2、32、127 超出上下文，保持跳过。下一窗口固定取 161–192。匿名块映射为合成 ID，保留输入长度和相同完整块之间的共享关系。未保留自然语言、原始时间间隔或原始解码长度。

```bash
python -m macro.qwen35_cost_replay --trace trace.jsonl
# populate 服务
python -m macro.qwen35_cost_replay --populate --out populate.jsonl
cp "$STORE/dynamic-index.json" before.json
# trial 服务
python -m macro.qwen35_cost_replay --out trial.jsonl
cmp before.json "$STORE/dynamic-index.json"
# confirm 服务
python -m macro.qwen35_dynamic_replay --restart --out confirm.jsonl
cmp before.json "$STORE/dynamic-index.json"
```

其中 `STORE` 为上述前缀库的绝对路径。将各服务配置保存为 `populate.cfg`、`trial.cfg`、`confirm.cfg`，客户端与各 worker、调度器的日志放入同一目录。

- 每波 8 条请求同时提交，请求重置 APC 后再计时，等待全部完成再执行下一波。三种读路径及加盐对照均采用相同输入。固定生成 16 个 token，温度为零，忽略 EOS。每条路径先预热全部 64 条一次，后计时四轮。
- 每波四种路径的执行顺序按 Williams 设计轮换。对每组固定输入，四种路径在各位置出现一次，各有序相邻组合出现一次。共有 32 波预热和 128 波计时，保留全部慢波次。加盐对照绕过外部读写，同一服务内其余路径不加盐。
- 无排队项的成本对照仍包含快照固定状态、每卡有效传输、页填充和余量。两种成本路径均以 55 μs/token、400 MiB/s、固定 20 ms、余量 15 ms 为本次预设参数，依据上一轮量级选取，未在线拟合。仅当节省时间严格超过估算开销时回载。参数并非硬件常数。
- 吞吐按总输出 token 数除以对应波次的总秒数计算。首 token P95 从流式客户端收到的首个非空 token ID 计时，采用最近秩。HBM 就绪 P95 按每请求较慢 rank 统计。输出摘要与同输入同轮加盐请求比较，另与固定的第一轮加盐结果比较。

## 数据审计

```bash
python -m macro.qwen35_cost_results measurements.json.gz --export . > summary.json
python -m macro.qwen35_cost_results macro/diagnostics/qwen35-reload-cost-20261218/measurements.json.gz
```

首条命令仅在本地有输入和服务日志时使用，将候选前缀与实际索引按完整哈希对齐。第二条直接复算归档，使用标准库即可。归档保留预热和计时的请求摘要、调度决策、两卡事件与初始索引。请勿发布原始 token 数组、KV 或权重。
