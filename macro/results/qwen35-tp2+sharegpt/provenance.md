# 2026-12-21 ShareGPT 双卡回放的版本溯源

[运行标识](identity.json)及[逐请求归档](matched-replays.zip)来自
[dc9521cb](https://github.com/KimmoZAG/SuperLoad/tree/dc9521cb0d6aa9334f289961f7448ff2301b94c7/macro/results/qwen35-tp2%2Bsharegpt)。
[离线核验](audit.json)直接读取该提交的文件。数据归档提交与构建插件的提交分别记录。

| 项目 | 记录的版本或 SHA-256 |
| --- | --- |
| SuperLoad | 0.8.0 |
| 运行标识中的插件提交 | `de5c271e5cffd82827c7148e053bb0fd47ffa034` |
| 运行标识中的插件 wheel | `b35b56e114c71830d9f1544d1574a7f07bf4fdde72d9e8dac1796a71164eb963` |
| LMCache 0.5.9 | `1f3b3a4732d912fb91d93828f83f2e374a234671` |
| LMCache Ascend 0.5.9 | `1b30f2b3ecbe110470ba1d643e46a9951d3653be` |
| vLLM | `0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665` |
| vLLM Ascend | `5cb98caaadeff42b5b62b996e34bb2aaa29d20fd` |
| ShareGPT 计划 | `c5281c7cfd9340ce57139db6028e13948b22b1be0f577bd848ec8ab13830f0b4` |

## 证据范围

原始提交号在 vLLM-HUST/SuperLoad 和 KimmoZAG/SuperLoad 的 GitHub 提交接口均未解析。
原始 wheel 未随结果归档，尚无法通过公开文件确认构建来源。保留原记录，不以当前主线或同版本
的其它构建代替。性能数据仅作诊断，不能据此确认特定公开提交的性能或完整输出一致性。

原始归档中，两个系统的 28 条输入摘要、前缀长度、生成长度及顺序均可逐一核对。
SuperLoad 的 56 条读取事件可核对至请求及 TP rank。LMCache 的命中信息为预热与计时合计，
只能核对汇总计数。模型配置、分词器和权重索引的摘要见运行标识，未提供全部权重分片的摘要。

## 独立检查

在研究仓根目录执行下列命令。第一条复算所有可公开检查的配对和文件摘要。
第二条适用于持有原始构建文件的情况，先核对 wheel 整体摘要和版本，再按相对路径逐个核对
包内 Python 源文件的字节，缺失、多出或不同的模块都会失败。核验只读取归档，不导入待查插件。

```bash
python3 -m macro.qwen35_sharegpt_audit
python3 -m macro.qwen35_sharegpt_audit --wheel /path/to/original.whl --source /path/to/plugin
```
