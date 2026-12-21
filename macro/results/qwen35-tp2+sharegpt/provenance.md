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

运行标识中的完整提交号对应[插件源码 de5c271e](https://github.com/vLLM-HUST/SuperLoad/commit/de5c271e5cffd82827c7148e053bb0fd47ffa034)。
维护仓的[复跑说明](https://github.com/vLLM-HUST/SuperLoad/blob/778f4f9/docs/qwen35-tp2.md)
也指定了这一版本。GitHub 和本地 Git 返回的根树对象均为 `edce553472e2a0526831eb97518cd09bb7bf7b9e`。
[源码清单](source.json)覆盖构建配置、32 个 Python 文件和扩展清单。核对时从该提交导出文件，
在 Python 3.12 下重建 wheel，包内这 33 个文件与 Git 对象逐字节相同。

原始 wheel 未随实验归档。上表保留其记录的摘要，尚未直接验证原包。重新打包的 ZIP 时间戳、
元数据和构建环境可能不同，源码核验不证明原始安装文件逐字节相同。性能数据仅作诊断。

原始归档中，两个系统的 28 条输入摘要、前缀长度、生成长度及顺序均可逐一核对。
SuperLoad 的 56 条读取事件可核对至请求及 TP rank。LMCache 的命中信息为预热与计时合计，
只能核对汇总计数。模型配置、分词器和权重索引的摘要见运行标识，未提供全部权重分片的摘要。

## 独立检查

在研究仓根目录执行下列命令。用 Git 归档导出插件，避免工作区换行转换。
最后一条只适用于持有原始构建文件的情况，先核对 wheel 整体摘要和版本，再按相对路径逐个核对
包内源码和清单。核验只读取归档，不导入待查插件。

```bash
python3 -m macro.qwen35_sharegpt_audit
git clone https://github.com/vLLM-HUST/SuperLoad.git plugin-repo
mkdir plugin-snapshot
git -C plugin-repo archive de5c271e5cffd82827c7148e053bb0fd47ffa034 | tar -x -C plugin-snapshot
python3 -m macro.qwen35_sharegpt_audit --source plugin-snapshot
python3 -m macro.qwen35_sharegpt_audit --wheel /path/to/original.whl
```
