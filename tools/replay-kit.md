# Qwen3.5-35B-A3B 双卡 ShareGPT 离线复算

本包来自[研究仓的配对核验](https://github.com/KimmoZAG/SuperLoad/tree/3a6920f02d92c2e9fce45e4d6240af6a64396368/macro/results/qwen35-tp2%2Bsharegpt)。
解压后在本文件所在目录运行，使用 Python 3.10 或更新版本的标准库，无需联网、模型、NPU 或安装插件。

```bash
python -E -S -m macro.qwen35_sharegpt_results
python -E -S -m macro.qwen35_sharegpt_audit
```

第一条复算两套系统的指标，第二条核对请求配对、SuperLoad 双卡回载事件和 LMCache 汇总命中计数。
对照 `macro/results/qwen35-tp2+sharegpt/` 下的 `summary.json` 和 `audit.json`。
计时请求的 `measured` 应为 24 对、首 token 相同 24 对、完整输出相同 18 对。
另有 4 对预热请求。每个系统仅测一轮，结果仅供诊断，不能证明任务准确率或质量等价。

原始测量仅保留输入输出摘要。不能从本包还原对话、定位分叉 token 或重新发起模型推理。
[版本溯源](https://github.com/KimmoZAG/SuperLoad/blob/3a6920f02d92c2e9fce45e4d6240af6a64396368/macro/results/qwen35-tp2%2Bsharegpt/provenance.md)中的
`--wheel` 专门核验实验时的原始 wheel。发布页提供的是重建包，请使用发布页的 SHA256SUMS 核对。

如同时解压了发布页提供的 Python 源码包，可另外检查源码及扩展清单。

```bash
python -E -S -m macro.qwen35_sharegpt_audit --source ../superload_kv-0.8.0
```
