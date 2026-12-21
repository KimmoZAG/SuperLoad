# 重建插件与双卡离线复算包

在包含本工具的插件仓根目录执行。两个本地克隆都需要包含指定历史提交。
构建工具从研究仓的固定提交读取 `source.json`，据此导出插件源码，执行原始复算程序并比对 `audit.json`，
最后检查 wheel 的文件集合、版本与载荷。构建只写入新的输出目录，不上传文件或创建标签。

```bash
git clone https://github.com/KimmoZAG/SuperLoad.git ../superload-research
python -m venv .venv
. .venv/bin/activate
python -m pip install build==1.6.1 setuptools==84.2.1 wheel==0.48.0 packaging==26.4 pyproject_hooks==1.3.3
python tools/build_release.py --research ../superload-research --out dist/preview-1
python -I -m unittest discover -s tools -v
```

仅在相同构建环境下比较整个压缩包的摘要。系统换行、压缩库和构建工具版本都可能改变归档字节。
更新实验时先审查研究仓提交及清单，再同步工具中的固定提交、文件列表、说明和测试。
