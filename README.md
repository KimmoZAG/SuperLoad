# SuperLoad

**R115 · 课题分工**　张睿诚（`@KimmoZAG`，跟进）  
**论文与复核**　[长前缀回载后的生成分叉能否归因于读盘](docs/research/r115/README.md) · [复算说明](docs/research/r115/reproduction.md) · [intellistream/SuperLoad-paper](https://github.com/intellistream/SuperLoad-paper)

SuperLoad 是 vLLM-HUST 的昇腾 KV 前缀回载插件。它将存储读取和 H2D 拷贝放在两个有界阶段，优先推进已到达的低回载量请求，缩短其等待 KV 就绪的时间。

维护者依次为 [黄振业](https://github.com/Kakoyi945)、[张睿诚](https://github.com/KimmoZAG)。指导老师为 [张书豪](https://github.com/ShuhaoZhangTony)。

## 下载预发行版

[0.8.0 Preview 1](https://github.com/vLLM-HUST/SuperLoad/releases/tag/v0.8.0-preview.1) 提供[安装包](https://github.com/vLLM-HUST/SuperLoad/releases/download/v0.8.0-preview.1/superload_kv-0.8.0-py3-none-any.whl)和[双卡 ShareGPT 离线复算包](https://github.com/vLLM-HUST/SuperLoad/releases/download/v0.8.0-preview.1/qwen35-tp2-sharegpt-audit.zip)。安装包从实测提交重建。复算只需 Python 标准库，无需模型或昇腾卡。下载后请先[校验文件](docs/releases.md)。

## 安装与启动

Qwen3.5-35B-A3B 使用独立的实验性双卡入口 `SuperLoadHybridConnector`。请按[双卡配置与限制](docs/qwen35-tp2.md)启动，保留混合 KV 管理和前缀缓存，分别为两个 rank 保存全注意力 KV 和线性注意力状态。

### 单卡标准注意力

先准备 Linux 和单卡昇腾 vLLM/Ascend 环境。插件使用 vLLM 0.23 系列的 V1 KV 连接器接口，并要求单组、连续的标准注意力 K/V。Direct I/O 需要支持 `O_DIRECT` 的文件系统。

```bash
python -m pip install --no-deps "git+https://github.com/vLLM-HUST/SuperLoad.git"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_HUST_SUPERLOAD_ENABLE=1
```

如果部署已有 `VLLM_PLUGINS` 白名单，向现有列表追加 `superload` 并保留昇腾平台所需条目。把下列配置保存为 `kv-transfer.json`，并设置实际模型和前缀库路径。

```json
{
  "kv_connector": "SuperLoadConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "path": "/absolute/path/to/prefix-store",
    "mode": "load",
    "io": "direct",
    "policy": "superload",
    "short_pages": 6,
    "first_chunk_pages": 2,
    "chunk_pages": 8,
    "tail_chunk_pages": 28,
    "buffer_pages": 28
  }
}
```

```bash
vllm serve /path/to/Qwen2.5-3B-Instruct \
  --tensor-parallel-size 1 --dtype bfloat16 --enforce-eager \
  --block-size 128 --max-model-len 6144 --max-num-batched-tokens 6144 \
  --disable-hybrid-kv-cache-manager --no-enable-prefix-caching \
  --kv-transfer-config "$(cat kv-transfer.json)"
```

前缀库需要用同一模型、精度、块大小和 KV 布局生成。可先把配置改为 `"mode": "seed"` 并启动一次服务，逐条提交需要缓存的提示，确保每条提示的新鲜 prefill 可在一个调度步内完成。结束种子服务后，切回 `"mode": "load"` 并重启。回放时，请求的 token 序列必须以已保存的前缀开头。原始 ShareGPT 种子与回放入口见 [实验说明](https://github.com/KimmoZAG/SuperLoad/blob/eeecf7c9986e539863f931826b26d64b5b4b603a/docs/vllm-ascend.md)。

安装后默认关闭。启动日志的 `installed` 表示当前进程已注册连接器，worker 的 `runtime_effective` 在 SuperLoad 调度策略成功回载首个请求后记录。两类事件都带 PID。可设置 `VLLM_HUST_SUPERLOAD_EVIDENCE=0` 关闭这两类日志。

回滚时移除服务的 SuperLoad KV transfer 配置，取消 `VLLM_HUST_SUPERLOAD_ENABLE` 或设置 `VLLM_HUST_SUPERLOAD_KILL_SWITCH=1`，然后重启。Kill switch 优先于启用开关。旧实验所用的显式 `kv_connector_module_path` 入口仍可复用，也受 kill switch 控制。

## 实测效果

[双卡 Qwen3.5 ShareGPT 复测](https://github.com/KimmoZAG/SuperLoad/tree/3a6920f02d92c2e9fce45e4d6240af6a64396368/macro/results/qwen35-tp2%2Bsharegpt)中，SuperLoad 与 LMCache 的 24 对计时请求首 token 全部一致，16 token 完整输出有 18 对一致。[双卡诊断与输出一致性](docs/evidence.md)列出时延、吞吐和复算范围。并发时存在输出差异，请先在目标任务上验证。

在单张昇腾 910B2 的 ShareGPT 会话续接回放中，相比同后端固定 2 页 FIFO，2/8/28 页变块配置将低回载量组首 token P95 从 **1,678.01 ms** 降至 **523.45 ms**，生成吞吐从 **44.43** 提高到 **49.59 token/s**。固定 8 页配置的吞吐更高，高回载量组首 token P95 也更低。指标来自打包前的四配置对照，适用范围与复算命令见 [实测证据](docs/evidence.md)。

[KV 回载 Python 接口](docs/library.md) · [研究综述与配对实测](docs/research/overview.md) · [相关工作与参考文献](docs/research/references.md) · [研究项目与完整公开报告](https://kimmozag.github.io/SuperLoad/)

主分支 CI 的 Python 3.12 任务通过后会将该提交的 wheel、提交号及校验值保留 14 天。
临时构建仅用于回归排查，正式下载请使用[插件发布页](https://github.com/vLLM-HUST/SuperLoad/releases)。
