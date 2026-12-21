# 下载、校验与离线复算

[0.8.0 Preview 1 发布页](https://github.com/vLLM-HUST/SuperLoad/releases/tag/v0.8.0-preview.1)面向有仓库读取权限的开发者。
Git 标签 `v0.8.0-preview.1` 指向实验记录中的[插件提交](https://github.com/vLLM-HUST/SuperLoad/commit/de5c271e5cffd82827c7148e053bb0fd47ffa034)。
包内版本仍为 `0.8.0`。它默认关闭。

| 文件 | 用途 |
| --- | --- |
| [wheel](https://github.com/vLLM-HUST/SuperLoad/releases/download/v0.8.0-preview.1/superload_kv-0.8.0-py3-none-any.whl) | 在已有 vLLM Ascend 环境安装插件 |
| [Python 源码包](https://github.com/vLLM-HUST/SuperLoad/releases/download/v0.8.0-preview.1/superload_kv-0.8.0.tar.gz) | 包含构建配置、源码、扩展清单及单元测试 |
| [ShareGPT 离线复算包](https://github.com/vLLM-HUST/SuperLoad/releases/download/v0.8.0-preview.1/qwen35-tp2-sharegpt-audit.zip) | 研究仓的逐请求摘要、双卡事件、运行标识及复算程序 |
| [provenance.json](https://github.com/vLLM-HUST/SuperLoad/releases/download/v0.8.0-preview.1/provenance.json) | 两个仓库的提交、构建环境及原始和重建 wheel 的独立摘要 |
| [SHA256SUMS](https://github.com/vLLM-HUST/SuperLoad/releases/download/v0.8.0-preview.1/SHA256SUMS) | 上述四个文件的 SHA-256 |

## 校验下载

从发布页下载五个附件，或用已登录的 GitHub CLI 下载。在 Linux 下执行以下命令。若已下载，跳过第一条。

```bash
gh release download v0.8.0-preview.1 --repo vLLM-HUST/SuperLoad
echo '5206dbc1a62355b5ccbce8015051737c63f9c6fa56fbccf287af2e9eb71fb7bb  SHA256SUMS' | sha256sum -c -
sha256sum -c SHA256SUMS
```

如只需要复算包，可直接核对该文件的 SHA-256 为
`603d5a0a2c2a3adcdc3247f408267b524af696e42fe0d23450e759f2c52559b6`。
核对失败时请停止使用对应文件。

## 离线核验 ShareGPT

运行环境为 Python 3.10 或更新版本。进入解压目录后运行原研究仓的两个模块。

```bash
python -m zipfile -e qwen35-tp2-sharegpt-audit.zip audit
cd audit
python -E -S -m macro.qwen35_sharegpt_results
python -E -S -m macro.qwen35_sharegpt_audit
cd ..
```

第一条复算命令输出[表格指标](evidence.md)，第二条核对配对输入、两卡事件和汇总命中计数。
检查 `measured` 中的 `n=24`、`first=24`、`full=18`。预热 4 对另计。
归档只保留输入输出摘要，无法定位具体分叉位置。另见[研究仓的证据范围](https://github.com/KimmoZAG/SuperLoad/blob/3a6920f02d92c2e9fce45e4d6240af6a64396368/macro/results/qwen35-tp2%2Bsharegpt/provenance.md)。

## 安装重建包

在已有 vLLM Ascend 的独立环境执行以下命令，再按[双卡说明](qwen35-tp2.md)配置。
如果已有同版本插件，pip 可能跳过安装。请在干净环境核验，避免沿用来源不明的同版本安装。

```bash
python -m pip install --no-deps ./superload_kv-0.8.0-py3-none-any.whl
python -c "from importlib.metadata import version; print(version('superload-kv'))"
```

重建 wheel 内 32 个 Python 文件和扩展清单与研究仓的源码锁逐字节一致。
原始实验 wheel 没有归档。研究脚本的 `--wheel` 会要求原始文件整体摘要相同，请勿用它检验重建包。
