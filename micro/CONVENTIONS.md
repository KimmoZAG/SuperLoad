# micro/ 归档与命名约定

## 目录职责

| 目录 | 职责 |
| --- | --- |
| `contention/` | 问题验证：单通道队首阻塞是否存在、代价多大。8 MiB 页、layer-major、四个到达条件。 |
| `workloads/` | 五方法正式对照的实验入口，**同时是全 micro 的共享库**：`comparison_data.py` 的 `p95`/`PROFILES`/`verify_bytes`、`audit.py` 的 `extreme_pairs`、`summarize_results.py` 被 `contention/compare.py`、`ablations/nz_repair.py`、`ablations/parity_cache.py`、`scripts/audit_test_data.py` 和 CI 引用。包路径 `micro.workloads` 被 `.github/workflows/pages.yml` 直接调用，不可改名。 |
| `ablations/` | 单变量消融，一个 runner 一个实验。 |
| `transport/` | 队列深度 1 的裸传输基准。 |
| `tests/` | unittest，CI 用 `-s micro/tests` 发现。见 [tests/README.md](tests/README.md)。 |
| `tool-agent/`、`public-workloads/` | `workloads/` 那两批已发布实测数据。放在 `micro/` 顶层而不是 `workloads/` 下，是为了避开与 `workloads/public-workloads.md`、`public_workloads.py`、`public-workloads-sources.json` 等同名前缀混淆。 |

## 结果目录

- 位置为 `<子域>/<主题>/`，**不设 `results/` 中间层，路径不带日期**。测量日期、设备与实现提交记在 `provenance.json` 里。
- 主题用小写连字符英文，与 runner 名对应（`progressive_chunks.py` → `progressive-chunks/`）。
- 负载名沿用 `AGENTS.md` 术语：`tool-agent`、`mooncake-conversation`、`qwen-to-b`、`qwen-to-c`、`freeinference`、`bailian-to-c`。
- 目录名必须与数据内容相符。历史教训：原 `six-methods-2026-12-03/` 内只有 `COMPARISON_METHODS` 的五个方法，已改名 `five-methods/`。

### 必备文件

| 文件 | 说明 |
| --- | --- |
| `README.md` | 人读结论。首段写明数据存放属于下面三种情况的哪一种。 |
| `summary.json` | **纯派生产物**，由 `recompute.py` 从 `measurements.zip` 完整重算。不得加入任何非派生字段——`scripts/audit_test_data.py` 会对 `tool-agent`、`public-workloads` 做精确比对，`ablations/aiv-reuse-bailian-to-c/recompute.py` 会整体重生成，`ablations/mooncake_window_chunks.py --validate-12-with` 会以固定四键结构覆写。 |
| `measurements.zip` | 逐窗口/逐请求原始记录 + 计划 + 设备记录。发布后内容不再改动。 |
| `provenance.json` | 版本与归类元数据，见下。 |
| `recompute.py` | 离线复算，不需 NPU，直接读本目录的 `measurements.zip`；与 `summary.json` 不一致时退出码非零。 |
| `release.json` | 仅 vendored 情况需要：`tag` / `asset` / `sha256` / `commit`。 |

### `provenance.json` 字段

```json
{ "schema": 1, "revision": 1,
  "measured_at": "2026-12-07",
  "device": "Ascend 910B2, device 0", "io": "direct",
  "implementation_commit": "<40 位 sha 或 null>",
  "implementation_commit_source": "release-manifest | publishing-commit | unknown",
  "runner": "micro/ablations/progressive_chunks.py",
  "recompute": "python micro/ablations/progressive-chunks/recompute.py",
  "data_location": "in-repo | vendored | release-only",
  "supports": { "design_point": 2, "topic": "…" },
  "notes": "…" }
```

`implementation_commit_source` 必须如实标注来源：`release-manifest` 取自 `release.json` 的 `commit`（最可靠）；`publishing-commit` 是把该结果目录首次加入仓库的提交（其中含产生数据的 runner，可用作 `git archive` 的基线）；`unknown` 表示归档与仓库都没有记录，此时 `implementation_commit` 为 `null`，**不要猜**。

### 数据存放的三种情况

1. **vendored**：`measurements.zip` 已签入，且与某个 GitHub Release 附件逐字节相同。`docs/test-data.json` 里同时出现在 `archives`（带 sha256）和 `releases`（`verification` 为 `vendored archive checked against original manifest; summary recomputed offline`，并有 `local_archive` 指回该 zip）。例：`tool-agent`、`public-workloads`。
2. **release-only**：逐条测量只在 Release 附件里，仓库内只签入派生汇总。`docs/test-data.json` 里只出现在 `releases`，`verification` 为 `pinned; attachment requires separate download and audit`，**不进 `archives`**。例：`ablations/read-priority`、`ablations/copy-priority`、`contention/` 的 2026-11-27 问题验证数据。
3. **in-repo**：没有 Release，签入的 `measurements.zip` 是唯一副本，**必须**登记进 `docs/test-data.json` 的 `archives`。例：`ablations/progressive-chunks`、`ablations/nz-hybrid`、`ablations/mooncake-continuous-12m`、`ablations/aiv-reuse-bailian-to-c`、`contention/five-methods`、`transport`。

## 就地更新已发布数据

同一实验重测时**更新现有目录，不新建带日期的目录**。

- 判据：负载 + 对照臂 + 指标三者都相同 → 就地更新，`revision` 加一；任一不同 → 新目录，因为那是另一个实验。
  例：`progressive-chunks`（合成 40 页，固定 2 / 固定 8 / 递进减半）与 `mooncake-continuous-12m`（真实轨迹 12 分钟，固定 2 / 风险模型 2-4-8-16 / 固定 16）是两个实验定义，不可合并——合成负载能隔离出「缩块来不及缩短已在途的那次读取」这个机制，真实轨迹里看不出来。
- 更新时同一次提交里改：`measurements.zip`、`summary.json`、`provenance.json` 的 `revision` 与 `measured_at`/`implementation_commit`、`docs/test-data.json` 的 `sha256`/`bytes`/`members`。
- 签入的 zip 就地替换是安全的，旧字节永久留在 git 历史里。
- Release 附件就地替换后旧字节在 GitHub 上不可恢复，替换前先确认旧数据导出的数字没有写进论文、竞赛提交包或展示页；`ablations/read-priority` 的逐条 run 只存在于 Release 里，替换即失去「换一个统计量重算」的能力。
- 「这个实验验证的策略是否仍是当前系统」不写进字段，由 `micro/README.md` 索引表的「状态」一列人工维护。**取代某个结果时必须同步改那一列。**

## Release 清单

- 命名 `<主题>-results-release.json`，放在产生它的子域根目录。
- 上层清单与 `results` 目录内的 `release.json` 必须**逐键相等**（`scripts/audit_test_data.py:52` 会断言），改一处必须改两处。
- tag 是历史标识符，**一律不改名**——改 tag 等于换下载 URL，会断掉文档与外部引用。tag 名里保留日期没有问题。
- 更新 Release 时优先在同一 tag 下追加新 asset（文件名区分），保留旧附件；确实要替换同名 asset 时按上一节确认。

## 登记与校验

- 每个签入的 `measurements.zip` 必须登记进 `docs/test-data.json` 的 `archives`（`path` / `categories` / `bytes` / `members` / `sha256`）。
- `scripts/audit_test_data.py` 末尾有反向扫描：`micro/` 下凡有 zip 未登记即失败。`macro/` 的缺口目前只告警。
- 每次改动后跑：

```sh
python -m unittest discover -s micro/tests -v
python scripts/audit_test_data.py
python -m micro.workloads audit
python3 report/build.py
python scripts/check_links.py
```

## 图

沿用 `AGENTS.md`：一律放实验目录的 `figures/` 子目录，展示页用图由报告构建复制到 `build/site/figures/`。

## 文档语言

`micro/` 下所有 README 与协议文档用中文，术语以 `AGENTS.md` 为准；代码内 docstring 与标识符用英文。

## 统计口径

分位数用最近秩法，逐轮计算后取轮间中位数，不合并全部轮次再取分位；配对效应用配对增量中位数；给区间时用配对 bootstrap 并保留窗内关联。样本量小时要写明最近秩分位数实际等于第几差值——36 个窗口的 P95 就是第二大值、P99 就是最大值，单个离群窗口即可改变结论。
