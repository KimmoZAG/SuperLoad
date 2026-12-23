# Qwen3.5-35B-A3B 双卡解码漂移与 GDN 批次对照

[实测和局限](diagnostics/qwen35-decode-20261220/README.md) · [上轮混合预填充](qwen35_mixed.md)

## 本地复算

在研究仓根目录用 Python 3.11 或更新版本即可复算。归档包含合成输入的编号和摘要、
逐请求输出和候选 token 摘要、API 返回的 logprob、实际调度区间、回载决策、双卡事件和张量摘要。
不含文本、原始 token 列表或模型权重。小词表的单 token 摘要可以枚举，仅适合公开合成数据。
离线可以验证统计与事件之间的一致性，无法从摘要重新生成张量。

```bash
d=macro/diagnostics/qwen35-decode-20261220
python -m macro.qwen35_decode_results "$d/decode.json.gz"
python -m macro.qwen35_gdn_results "$d/gdn.json.gz"
python -m macro.qwen35_path_results "$d/path.json.gz" "$d/gdn.json.gz"
python -m unittest discover -s macro/tests -p 'test_qwen35_decode*.py'
```

先对齐 HTTP ID、调度器 ID、两卡读取和成本决策。每条输入从 0 或两卡已读长度开始，
连续覆盖整个提示和后续 15 个解码输入。最后一段预填充产生第 1 个输出 token，首个解码步产生第 2 个。
分叉位置从 1 计数。候选顺序按 logprob 降序，并列时将实际贪心选择排在首位。
只在两个序列的共同历史上比较，包含首次分叉这一步。分差为返回的前两名 logprob 之差。
零值表示接口精度下的并列。较早分差改变的绝对容差为 1e-5。
按实际读取拆组时，同一请求两遍可能落入不同组。重算组也可能与回载请求同批。

## 双卡复现

按[混合预填充实验](qwen35_mixed.md)的输入和 serial 步骤准备 `inputs`，保留冻结索引和对应存储。
使用[环境记录](diagnostics/qwen35-decode-20261220/identity.json)中的版本、路径和启动参数。
第三方依赖包含 aiohttp、vLLM、vLLM Ascend 和适配的 CANN / torch-npu 环境。
让服务导入指定插件 wheel，并将研究仓置于 wheel 后，以便导入实验调度器。客户端和复算使用研究仓。
这些私有接口只适用于记录的版本、单一受信客户端、TP2、同步 eager 和无推测解码的本机开发服务。
禁止在有其他流量的服务启用开发模式、切换策略或挂接这些观测函数。

以下代码在研究仓根目录生成每组配置。每个文件前缀只使用一次，已有日志请换空目录。
先启动一组服务，等健康检查成功，在另一个终端执行对应客户端。每组结束后停服，确认两卡退出再启动下一组。

```bash
python - <<'PY'
import gzip, json
from pathlib import Path
root = Path("inputs").resolve()
archive = Path("macro/diagnostics/qwen35-decode-20261220/decode.json.gz")
options = json.loads(gzip.decompress(archive.read_bytes()))["options"]
for name in ("decode", "probe", "path", "width"):
    base = root / name
    extra = dict(options, path=str(root / "store"), stats_path=str(base))
    cfg = dict(kv_connector="SuperLoadHybridConnector", kv_role="kv_both", kv_connector_extra_config=extra)
    base.with_suffix(".cfg").write_text(json.dumps(cfg))
    base.with_suffix(".policy").write_text("single")
PY
```

启动时设置 `VLLM_HUST_SUPERLOAD_ENABLE=1`、`VLLM_SERVER_DEV_MODE=1` 和
`SUPERLOAD_PROBE_PATH="$PWD/inputs/$name"`。用 `vllm serve` 后接环境记录中的 `serve_args`，
按组追加 `worker_args`，最后附加 `--kv-transfer-config "$(cat inputs/$name.cfg)"`。
调度器记录每步更新前的偏移。每波前重置 APC，加盐对照始终本地重算，未加盐请求允许按成本回载。
每组结束后将动态索引和冻结副本逐字节比较。

```bash
# decode
python -m macro.qwen35_decode_replay --directory inputs --policy inputs/decode.policy --out inputs/decode.jsonl

# probe
python -m macro.qwen35_gdn_replay --directory inputs --prefix inputs/probe
python -m macro.qwen35_decode_isolation --directory inputs --prefix inputs/probe

# path
python -m macro.qwen35_path_replay --directory inputs --prefix inputs/path
python -m macro.qwen35_target_replay --directory inputs --prefix inputs/path

# width
python -m macro.qwen35_path_replay --directory inputs --prefix inputs/width

# 停服后导出新归档，保留原有实测
python -m macro.qwen35_decode_results inputs/decode.json.gz --export inputs
python -m macro.qwen35_gdn_results inputs/gdn.json.gz --export inputs
python -m macro.qwen35_path_results inputs/path.json.gz inputs/gdn.json.gz --export inputs
```

## 对照设计

- decode 使用 8 条预热、9 条串行参考各两遍和 64 条输入的双策略交叉对照。
  每波 8 条，逐波轮换四个条件的顺序，第二遍反向执行。shared 允许多个预填充，
  single 每步限制一个预填充，均保留并行解码。主统计排除预热和串行参考。
- probe 分别运行 153 号全量预填充、150 号回载 4096 token 后的 782 token 后缀。
  挂接前、挂接时、撤下标记后各运行一次。取两个 TP rank 第 0、1、38 层的预填充和首个解码步。
  保留服务原始结果。预填充复制初态并反转最多 65 token 作为陪测序列，重建变长元数据。
  递推先提取原位更新前的活动状态，陪测行对 value 取负。两者在 1、2、4、8 条序列中复放，
  目标位于首尾。另对两种输入投影使用相反数填充其余行，增加 128 和 1024 行测试。
  逐字节比较输出、终态及原位更新结果，记录变化元素数、最大绝对误差、误差与参考平方和。
- probe 后半段关闭算子复放，153 号首先独立预填充，分别加入不同长度、内容和顺序的其他请求，
  全部加盐。按实际调度确认顺序，比较等长对照和反向复测。跨批调度可能随系统状态改变。
- path 在另一服务复现单独和单个同批请求的三种组合，在前两个解码步取第 0 行，逐卡核对
  实际批内请求 ID、调度宽度和卷积模式。记录前四层归一化、前三层 GDN 内部检查点及全部
  40 层 MLP 输出。仅比较输入 token 历史一致的步骤。先出现摘要变化的位置是观测边界，
  不能直接定位到某条算子指令。最后撤下标记，单独复测 137 号和三个指定同批请求。
- width 用与 path 相同的 8 波输入，在首个解码步重放第 0 层的 QKVZ 输入投影。
  对每个目标行用相同权重单独投影，再用其相反数填充其余行并逐一改变矩阵行数。
  比较真实同批结果、单行结果和相同行数的合成批结果，保留服务原始输出。旁路观察第 2 层
  可挂接的共享专家、路由专家和 MLP 边界。该进程只运行 153 号对照。
