"""Rebuild the published Qwen3-8B Bailian To-B archives, summaries and README from the job directories.

Reads the matched (original-arrival) and paced (3x stretched) four-system replay jobs,
trims each result record to {warmup, timed} rows, repacks them with the public plan and
a provenance record into the two published ZIPs, rewrites both summary JSONs and this
folder's README, and cross-checks every metric against each job's own summary.json.
Run recompute.py afterwards to verify the rebuilt artifacts against the replay plan.
"""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

METHODS = {"superload": "SuperLoad", "bidaw": "Bidaw", "strata-io": "Strata I/O", "lmcache": "LMCache"}
KEEP_FIELDS = ("arrival_ms", "blocks", "case_id", "finished_ms", "output_tokens",
               "planned_arrival_ms", "prompt_tokens", "storage_bytes", "token_ms", "ttft_ms")
PAGE_BYTES = 18874368
TRACE_URL = ("https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/"
             "0b4273a1d8a83935b9d9356e78f95c31f2ac64cf/qwen_traceB_blksz_16.jsonl")
DEFAULT_MATCHED_JOB = Path("/root/develop/hzy/qwen3-8b-bailian-to-b-720s-cap256.5nhp")
DEFAULT_PACED_JOB = Path("/root/develop/hzy/qwen3-8b-bailian-to-b-720s-stretch3-cap256.r4ht5")
DEFAULT_IMPL_SHA = "dd9cd19e78885e82954558ee9786532a7e0bd6ff"
MEASURED_ON = {"matched": "2027-01-02", "paced": "2027-01-01"}


def digest(path):
    checksum = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def trim_row(row):
    return {key: row.get(key) for key in KEEP_FIELDS}


def peak_pending(rows):
    events = sorted([(r["arrival_ms"], 1) for r in rows] + [(r["arrival_ms"] + r["ttft_ms"], -1) for r in rows])
    live = peak = 0
    for _, delta in events:
        live += delta
        peak = max(peak, live)
    return peak


def prom_sums(path):
    text = Path(path).read_text(errors="replace")

    def total(metric):
        values = re.findall(rf"^{re.escape(metric)}(?:\{{[^\n]*?\}})? (\S+)", text, re.M)
        return sum(int(float(value)) for value in values)

    return {"pages": total("lmcache_mp_l2_prefetch_load_completed_chunks_total"),
            "loads": total("lmcache_mp_l2_prefetch_load_submitted_requests_total")}


def load_raw(source, method, kind):
    if kind == "matched":
        path = source / ("lmcache/lmcache.json" if method == "lmcache" else f"{method}.json")
        return json.loads(path.read_bytes())
    with ZipFile(source) as archive:
        return json.loads(archive.read(f"{method}.json"))


def build_run(job, kind, out, impl_sha):
    archive_path = job / "bailian-to-b-four-systems.zip"
    job_summary = json.loads((job / "summary.json").read_bytes())
    inputs_prov = json.loads((job / "inputs/provenance.json").read_bytes())
    window = inputs_prov["windows"]["formal"]
    transform = inputs_prov["transform"]
    multiplier = int(round(transform["arrival_stretch"]))
    assert multiplier == (1 if kind == "matched" else 3), (kind, multiplier)
    measured_on = MEASURED_ON[kind]

    records, public_plan = {}, None
    paced_archive = None if kind == "matched" else ZipFile(archive_path)
    try:
        work = job / "work/formal"
        for method in METHODS:
            records[method] = load_raw(work if kind == "matched" else paced_archive, method, kind)
        if kind == "matched":
            public_plan = (job / "inputs/formal/public-serving-plan.json").read_bytes()
        else:
            public_plan = paced_archive.read("public-serving-plan.json")
    finally:
        if paced_archive is not None:
            paced_archive.close()

    if kind == "matched":
        prom_dir = job / "work/formal/lmcache"
        l2 = {phase: prom_sums(prom_dir / f"metrics-after-{phase}.prom") for phase in ("warmup", "measured")}
        pages = l2["measured"]["pages"] - l2["warmup"]["pages"]
        assert pages * PAGE_BYTES == job_summary["results"]["lmcache"]["ssd_read_bytes"], pages
        l2_note = ("pages/loads summed from lmcache_mp_l2_prefetch_load_completed_chunks_total and "
                   "lmcache_mp_l2_prefetch_load_submitted_requests_total in metrics-after-{warmup,measured}.prom")
    else:
        pages = job_summary["results"]["lmcache"]["ssd_read_bytes"] // PAGE_BYTES
        assert pages * PAGE_BYTES == job_summary["results"]["lmcache"]["ssd_read_bytes"]
        l2 = {"warmup": {"pages": 0, "loads": None}, "measured": {"pages": pages, "loads": None}}
        l2_note = ("counter files were removed with the run's work directory; the page delta "
                   f"({pages}) is recovered exactly from the published ssd_read_bytes and loads is null")

    results, systems, trimmed = {}, {}, {}
    for method in METHODS:
        record = records[method]
        warmup = [trim_row(row) for row in record["warmup_trials"][0]]
        timed = [trim_row(row) for row in record["trials"][0]]
        payload = {"warmup": warmup, "timed": timed}
        if method == "lmcache":
            payload["l2_completed"] = l2
        trimmed[method] = payload

        published = job_summary["results"][method]
        if method == "lmcache":
            ssd_bytes = (l2["measured"]["pages"] - l2["warmup"]["pages"]) * PAGE_BYTES
            ssd_requests = None
        else:
            ssd_bytes = sum(row["storage_bytes"] for row in timed)
            ssd_requests = sum(row["storage_bytes"] > 0 for row in timed)
        assert ssd_bytes == published["ssd_read_bytes"], (method, ssd_bytes, published["ssd_read_bytes"])
        assert len(timed) == published["requests"] == window["timed_requests"]
        assert sum(row["output_tokens"] for row in timed) == published["output_tokens"]

        engine = record.get("resolved_engine_config", {})
        results[method] = {
            "source": f"{kind}-replays.zip#{method}.json",
            "metrics": {"ttft_p99_ms": published["ttft_p99_s"] * 1000,
                        "tokens_per_s": published["generated_tokens_per_s"],
                        "response_p99_ms": published["response_p99_s"] * 1000,
                        "peak_pending_first_token": peak_pending(timed),
                        "ssd_read_bytes": ssd_bytes, "ssd_read_requests": ssd_requests},
            "resolved_engine_config": engine,
            "vllm_version": record.get("vllm_version"),
            "vllm_ascend_version": record.get("vllm_ascend_version"),
        }
        reload_config = record.get("reload_config")
        if reload_config is None:
            reload_config = {key: record[key] for key in ("ssd_offload_enabled", "allow_idle_prefetch_progress",
                                                          "load_failure_policy", "host_pool_pages", "chunk_size")
                             if key in record}
        systems[method] = {"resolved_engine_config": engine, "reload_config": reload_config}

    provenance = {
        "date": measured_on,
        "device": "Ascend 910B2",
        "device_bus": "0000:C1:00.0",
        "trace_selection": {
            "trace_url": TRACE_URL,
            "trace_sha256": inputs_prov["trace_sha256"],
            "source_ordinals_zero_based_inclusive": [window["warmup_ordinal_range"][0],
                                                     window["timed_ordinal_range"][1]],
            "warmup_ordinal_range": window["warmup_ordinal_range"],
            "timed_ordinal_range": window["timed_ordinal_range"],
            "excluded_over_context": inputs_prov["excluded_over_context"],
            "measured_window": {"start_s": inputs_prov["formal_window_s"][0],
                                "end_s": inputs_prov["formal_window_s"][1]},
            "warmup_requests": 129,
            "timed_requests": window["timed_requests"],
            "timed_output_cap": transform["output_token_cap"],
            "original_output_cap": transform["original_max_output"],
            "capped_requests": transform["capped_requests"],
            "max_num_batched_tokens": 12288,
            "max_num_seqs": 128,
            "ssd_read_workers": job_summary["ssd_read_workers"],
            "seed_pages": window["seed_pages"],
            "output_tokens_per_run": window["timed_output_tokens"],
            "timed_arrival_multiplier": multiplier,
            "timed_arrival_span_ms": int(round(transform["stretched_timed_arrival_span_s"] * 1000)),
            "plan_sha256": window["plan_sha256"],
        },
        "page_bytes": PAGE_BYTES,
        "hbm_kv_gib": job_summary["hbm_kv_mib"] // 1024,
        "host_pool_pages": job_summary["host_pool_pages"],
        "ssd_read_budget_pages": job_summary["ssd_read_budget_pages"],
        "strata_online_ssd_pages": job_summary["strata_online_ssd_pages"],
        "decode": "standard",
        "frozen_design_point_2_sha256": job_summary["workload"]["frozen_design_point_2_sha256"],
        "source_job": str(job),
        "source_archives_sha256": {"bailian_to_b_four_systems_zip": digest(archive_path)},
        "systems": systems,
        "lmcache_l2_completed_provenance": l2_note,
    }

    summary = {
        "model": "Qwen3-8B",
        "workload": "Qwen Bailian To-B Trace B",
        "trace_url": TRACE_URL,
        "measured_on": measured_on,
        "device": "Ascend 910B2",
        "device_bus": "0000:C1:00.0",
        "window_ms": [int(inputs_prov["formal_window_s"][0] * 1000),
                      int(inputs_prov["formal_window_s"][1] * 1000)],
        "timed_arrival_multiplier": multiplier,
        "warmup_requests": 129,
        "timed_requests": window["timed_requests"],
        "timed_output_cap": transform["output_token_cap"],
        "generated_tokens_per_run": window["timed_output_tokens"],
        "plan_sha256": window["plan_sha256"],
        "frozen_design_point_2_sha256": job_summary["workload"]["frozen_design_point_2_sha256"],
        "implementations": {"superload": impl_sha, "baseline": impl_sha},
        "results": results,
        "same_engine_except_system_scheduler": True,
    }

    with ZipFile(out / f"{kind}-replays.zip", "w", ZIP_DEFLATED) as archive:
        archive.writestr("public-serving-plan.json", public_plan)
        archive.writestr("provenance.json", json.dumps(provenance, ensure_ascii=False, separators=(",", ":")))
        for method in METHODS:
            archive.writestr(f"{method}.json", json.dumps(trimmed[method], separators=(",", ":")))
    return summary


def table_rows(summary):
    rows = []
    for method, name in METHODS.items():
        metrics = summary["results"][method]["metrics"]
        requests = metrics["ssd_read_requests"]
        count = str(requests) if requests is not None else "—"
        rows.append(f"| {name} | {metrics['ttft_p99_ms'] / 1000:.2f} | {metrics['tokens_per_s']:.2f} | "
                    f"{metrics['response_p99_ms'] / 1000:.2f} | {metrics['peak_pending_first_token']} | "
                    f"{metrics['ssd_read_bytes'] / 2**30:.2f} / {count} |")
    return "\n".join(rows)


def readme(matched_summary, paced_summary):
    return f"""# Qwen3-8B Bailian To-B 端到端回放

## 端到端测试结果

2027 年 1 月 2 日与 1 月 1 日，四套系统在单张昇腾 910B2 上各执行两轮计时回放，使用 Qwen3-8B、vLLM-Ascend 0.23.0、BF16 GQA NZ KV 和 `PIECEWISE` 执行图。各组均启用异步调度和设备前缀缓存，配置 36 GiB HBM KV、64 页主机 KV 池和 64 页 SSD 在途读预算。每个 KV 页含 128 token，单步预算为 12,288 token，最多同时运行 128 条序列，SSD 读取线程池上限为 256。

计时使用 Qwen 百炼 To-B Trace B 公开轨迹中序号 140,861 至 160,236 的 19,374 条连续请求（从 0 开始），原始窗口为 `[5907.929, 6627.929]` 秒（约 12 分钟），剔除 2 条超出 32,768 token 共享上下文的请求（序号 146,633 与 152,409）。129 条预热请求（序号 140,732 至 140,860）沿用原到达间隔。计时阶段使用常规解码，每条最多生成 256 个 token（1,351 条被截断，轨迹原上限 8,192），每轮各组均生成 1,339,320 个 token。[公开轨迹]({TRACE_URL})

### 原始到达速率（2027 年 1 月 2 日测）

计时请求按轨迹原始到达间隔回放。

{table_rows(matched_summary)}

### 到达拉长至 3 倍（2027 年 1 月 1 日测）

计时请求的到达间隔统一拉长至原来的 3 倍，覆盖约 2,159.9 秒；其余设置与上表完全一致。

{table_rows(paced_summary)}

SuperLoad 使用冻结的设计点 2（2、4、8、16 页选块策略，阻塞预算约 654 ms，epsilon≈0.0548，delta=0.01，256 读线程）。Bidaw 按同一回放计划补测，启用到达预取。Strata I/O 使用 vLLM FIFO 准入和 `best_effort` 预取，另配 32 页在线 SSD。LMCache 启用了 `--allow-idle-prefetch-progress`，L1 淘汰水位为 0.8，KV 加载失败策略为 `fail`。四组的解析引擎配置除系统调度器外完全一致（运行时已校验）。[运行协议](../../protocol.md#各系统参数设置)

## 数据与复算

[原始速率汇总 JSON](summary.json)与[逐请求数据 ZIP](matched-replays.zip)记录 1 月 2 日的原始到达间隔轮；[拉长轮汇总 JSON](paced-summary.json)与[逐请求数据 ZIP](paced-replays.zip)记录 1 月 1 日的 3 倍拉长轮。每个 ZIP 包含四组预热和计时记录、公开回放计划，以及含各系统实际引擎和回载配置的溯源文件。

两轮计时负载由[窗口派生工具](../../bailian_window_transform.py)从母作业输入派生（原速轮 `--arrival-stretch 1 --output-cap 256`，拉长轮 `--arrival-stretch 3 --output-cap 256`）；本目录的归档、汇总与说明页由 [build.py](build.py) 从两个作业目录打包生成，并对每项指标与作业自身的汇总交叉核对。逐请求时延结构对比（分档 TTFT、尾部构成、配对差值、并发与解码压力）使用[时延结构报告工具](../../bailian_latency_report.py)。

TTFT 从客户端提交请求计至收到首 token，完整响应时延计至响应结束。P99 取 19,374 条计时请求排序后的第 19,181 项。生成吞吐从首条计时请求提交计至最后一条响应结束。待首 token 峰值为计时阶段已提交、尚未收到首 token 的最大请求数。SSD 读取仅统计计时阶段：SuperLoad、Bidaw 和 Strata I/O 按逐请求归因汇总；LMCache 按 L2 预取完成块计数的前后差值乘页大小（18,874,368 字节）计算，其中拉长轮的计数文件已随工作目录清理，页数差值（1,031 页）由已发布 SSD 读取字节数精确恢复，加载计数记为 null。

在仓库根目录执行以下命令，核对请求并复算两张表中的指标。

```bash
python3 "macro/results/qwen3-8b+bailian-to-b/recompute.py"
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-job", type=Path, default=DEFAULT_MATCHED_JOB,
                        help="job directory of the original-arrival run")
    parser.add_argument("--paced-job", type=Path, default=DEFAULT_PACED_JOB,
                        help="job directory of the 3x stretched run")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent,
                        help="results folder to write into")
    parser.add_argument("--implementation-sha", default=DEFAULT_IMPL_SHA,
                        help="SuperLoad commit the runs were executed against")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    matched_summary = build_run(args.matched_job, "matched", args.out, args.implementation_sha)
    paced_summary = build_run(args.paced_job, "paced", args.out, args.implementation_sha)
    (args.out / "summary.json").write_text(json.dumps(matched_summary, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    (args.out / "paced-summary.json").write_text(json.dumps(paced_summary, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
    (args.out / "README.md").write_text(readme(matched_summary, paced_summary), encoding="utf-8")
    print(json.dumps({"matched": table_rows(matched_summary), "paced": table_rows(paced_summary)},
                     ensure_ascii=False, indent=1))
    for path in sorted(args.out.iterdir()):
        print(f"{path.name} {path.stat().st_size}")


if __name__ == "__main__":
    main()
