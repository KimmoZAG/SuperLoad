# R115 输出分叉复核

[返回初稿](README.md) · [原始附件目录](https://github.com/intellistream/SuperLoad-paper/tree/96d79af7b5658ef5adb9001c07725010e4c7a033/reviews/r115/docs/qwen35-output-audit)

两项核查都可以在 CPU 上完成。下文的文件来自固定提交。保持各次实验的输入分开，避免用早期的案例表复算初稿。

## 12 月 20 日的 29 次分叉

打开[配对摘要](https://github.com/KimmoZAG/SuperLoad/blob/dcfbe2986f3db79cb05638ad23050a43032d4c67/macro/diagnostics/qwen35-decode-20261220/decode-summary.json)，分别查看 `shared` 和 `single` 的 `paired`、`read` 和 `recompute`。每组 `n` 为配对总数，`first` 和 `full` 分别记录首 token 一致和 16 token 全部一致的配对数。下表的分叉数取各自分组的 `n - full`。

| 预填充 | 配对数 | 首 token 一致 | 全部一致 | 本请求读盘时分叉 | 本请求未读盘时分叉 |
| --- | ---: | ---: | ---: | ---: | ---: |
| shared | 128 | 124 | 109 | 1/14 | 18/114 |
| single | 128 | 128 | 118 | 1/16 | 9/112 |
| 合计 | 256 | 252 | 227 | 2/30 | 27/226 |

- 全部分叉共 256 − 227 = 29 对，其中 252 − 227 = 25 对在首 token 之后才分叉。
- 目标请求未读盘的分叉占 27 ÷ 29 ≈ 93.1%。同波其他请求仍可能读盘。两个策略选择的回载样本不同，不能从分组比例推断读盘对分叉概率的因果影响。

要从[逐请求记录](https://github.com/KimmoZAG/SuperLoad/blob/dcfbe2986f3db79cb05638ad23050a43032d4c67/macro/diagnostics/qwen35-decode-20261220/decode.json.gz)重新生成摘要，请在[研究仓的固定版本](https://github.com/KimmoZAG/SuperLoad/blob/dcfbe2986f3db79cb05638ad23050a43032d4c67/macro/qwen35_decode.md#本地复算)根目录使用 Python 3.11 或更新版本运行以下命令。

```sh
python -m macro.qwen35_decode_results macro/diagnostics/qwen35-decode-20261220/decode.json.gz
```

## 12 月 18 日的 25 次分叉

下载[只读归档](https://raw.githubusercontent.com/KimmoZAG/SuperLoad/7e6fb4a45a9fccdb63311254184cc93011cfbc31/macro/diagnostics/qwen35-reload-cost-20261218/measurements.json.gz)和[写回归档](https://raw.githubusercontent.com/KimmoZAG/SuperLoad/9a2e3c069a43f215b64c373a281470b1cce40de5/macro/diagnostics/qwen35-writeback-20261218/measurements.json.gz)，分别命名为 `reload.gz` 和 `writeback.gz`，放到仓库之外的同一空目录。两份远程文件同名，请避免覆盖。

在该目录中按下列命令执行。把第一行改为插件仓中的实际附件路径。使用 Python 3.10 或更新版本，只需标准库。程序读取前会核对两份输入的 SHA-256。

```sh
audit=/path/to/SuperLoad/docs/research/r115/qwen35-output-audit
python -B "$audit/audit.py" reload.gz writeback.gz --out regenerated
python -B "$audit/test_recurrence.py" reload.gz writeback.gz
diff -u "$audit/audit.json" regenerated/audit.json
diff -u "$audit/cases.csv" regenerated/cases.csv
```

预期两次文件比较均无差异。25 行案例中，本请求回载 2 行，仅同波其他请求回载 18 行，整波无回载 5 行。[重启复核测试](qwen35-output-audit/test_recurrence.py)还会核对 [recurrence.json](qwen35-output-audit/recurrence.json)，并检查校验标志异常、输入变化和两卡字节数不符三类反例。

[字段和写回实验说明](qwen35-output-audit/REPRODUCE.md) · [只读核查结论](qwen35-output-audit/README.md) · [重启后输出变体](qwen35-output-audit/recurrence.md)
