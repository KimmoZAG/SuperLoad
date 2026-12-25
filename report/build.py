"""Build the Agent prefix report from the pinned measurement Releases."""

import argparse
import html
import json
import shutil
import sys
from base64 import b64encode
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import comparison
from figures import HIGH_RELOAD_RANGE, LOW_RELOAD_RANGE
from overview import render_overview, render_poster_results
import prefix
import recompute
from release_data import ResultsRelease
from macro.sharegpt_serving import PUBLISHED_RESULTS
from superload.benchmark import COMPARISON_METHODS


STATIC = HERE / "static"
CONTENTION = ROOT / "micro" / "contention"
WORKLOADS = ROOT / "micro" / "workloads"
READ_ABLATION = ROOT / "micro" / "ablations" / "read-priority"
TOOL_AGENT = "mooncake-tool-agent"
FIGURE_VARIANTS = (".svg", "-mobile.svg", ".pdf")
COMPARISON_WORKLOADS = {
    TOOL_AGENT: (
        "Mooncake Tool & Agent",
        "用公开工具调用和 Agent 流量检验高回载量请求造成的队头阻塞，以及 SuperLoad 能否降低低回载量组的尾延迟。",
    ),
    "mooncake-conversation": (
        "Mooncake Conversation",
        "用同一平台的普通多轮对话，检验前缀回载争用和调度收益是否也出现在对话负载中。",
    ),
    "qwen-to-b": (
        "百炼 To-B API 自动化",
        "检验企业 API 自动化流量中高、低回载量请求有多常共现，以及共现时的调度收益。",
    ),
    "qwen-to-c": (
        "百炼 To-C 交互聊天",
        "用百炼的交互聊天流量，检验换一个服务平台后，前缀回载争用和调度收益是否复现。",
    ),
    "freeinference": (
        "FreeInference 编程与助手 Agent",
        "用真实的编程和助手会话，检验长前缀回载期间，低回载量请求能否更早就绪。",
    ),
}
COMPARISON_DESCRIPTION = "五种方法在三种 I/O 与主机缓冲配置下的 HBM 就绪 P95 及双请求吞吐"
RETIRED_ASSETS = (
    "report.js", "summary.json", "mixed-results.csv", "direct-ablation-summary.json",
    "vllm-chunks-measurements.zip", "vllm-connector-measurements.zip", "vllm-chunks-summary.json",
    "vllm-six-methods-16-token-measurements.zip", "vllm-six-methods-16-token-summary.json",
)
RETIRED_FIGURES = (
    "interactive-prefix-performance", "sparse-decode-performance",
    "latency-ecdf", "mechanism-ablation", "roce-stages",
    *(f"direct-io-ablation-{gap}ms{suffix}" for gap in (0, 25) for suffix in ("", "-mobile")),
    "vllm-chunk-comparison", "vllm-chunk-comparison-mobile",
    "vllm-ascend-serving", "vllm-ascend-serving-mobile", "vllm-connector-ttft", "vllm-connector-ttft-mobile",
)
RETIRED_MIXED_CHARTS = tuple(
    f"mixed-{metric}-{mode}.svg"
    for metric in ("prefix", "sparse", "throughput")
    for mode in ("buffered", "direct")
)


def svg_data_url(path):
    return "data:image/svg+xml;base64," + b64encode(path.read_bytes()).decode("ascii")


def figure(directory, name, alt, *, note="", inline=True):
    label = html.escape(alt)
    desktop = svg_data_url(directory / f"{name}.svg") if inline else f"figures/{name}.svg"
    mobile = svg_data_url(directory / f"{name}-mobile.svg") if inline else f"figures/{name}-mobile.svg"
    lazy = "" if inline else ' loading="lazy"'
    return (
        '<figure class="paper-figure"><picture>'
        f'<source media="(max-width: 48rem)" srcset="{mobile}">'
        f'<img src="{desktop}" alt="{label}" decoding="async"{lazy}></picture>'
        f'<figcaption>{note}<a href="figures/{name}.svg" aria-label="{label} SVG">SVG</a>'
        f'<a href="figures/{name}.pdf" aria-label="{label} PDF">PDF</a></figcaption></figure>'
    )


def arrival_figures(directory, name, description):
    return "".join(
        f'<article id="{name}-{gap}ms"><h3>{comparison.GAPS[gap]}</h3>'
        + figure(directory, f"{name}-{gap}ms", f"{comparison.GAPS[gap]} · {description}", inline=False)
        + "</article>"
        for gap in (25, 0)
    )


def comparison_figure_name(slug):
    return "method-comparison" if slug == TOOL_AGENT else f"method-comparison-{slug}"


def publish_experiment_figures(output):
    comparison_stems = tuple(
        f"{comparison_figure_name(slug)}-{gap}ms"
        for slug in COMPARISON_WORKLOADS
        for gap in comparison.GAPS
    )
    archives = (
        (CONTENTION, ("tool-agent-prefix",)),
        (WORKLOADS, ("recompute-crossover", *comparison_stems)),
    )
    sources = {
        experiment / "figures" / f"{stem}{variant}": f"{stem}{variant}"
        for experiment, stems in archives
        for stem in stems
        for variant in FIGURE_VARIANTS
    }
    sources[CONTENTION / "figures" / "contention.svg"] = "contention.svg"
    for extension in ("png", "pdf"):
        sources[READ_ABLATION / "figures" / f"read-priority.{extension}"] = f"read-priority-ablation.{extension}"

    output.mkdir(parents=True, exist_ok=True)
    published = {}
    for source, filename in sources.items():
        shutil.copyfile(source, output / filename)
        published[source.relative_to(ROOT).as_posix()] = f"figures/{filename}"
    return published


def load_comparison_workloads(tool_agent):
    summaries = {TOOL_AGENT: tool_agent}
    release = ResultsRelease.read(WORKLOADS / "public-workloads-results-release.json")
    with release.unpack(ROOT / "build" / "results") as results:
        for slug in COMPARISON_WORKLOADS:
            if slug == TOOL_AGENT:
                continue
            plan, runs = comparison.read(results / slug, workload="public-prefix-comparison")
            if plan["source"] != slug:
                raise ValueError(f"unexpected workload source in {slug}")
            summaries[slug] = comparison.summarize(plan, runs, include_methods=COMPARISON_METHODS)
    return summaries, release


def render_comparison_workloads(figures, assets, summaries, tool_agent_release, public_release):
    sections = []
    for slug, (title, purpose) in COMPARISON_WORKLOADS.items():
        is_tool_agent = slug == TOOL_AGENT
        name = comparison_figure_name(slug)
        summary = summaries[slug]
        if is_tool_agent:
            data_name = "comparison-summary.json"
            raw_link = download_link(tool_agent_release, "原始记录与回放计划")
            protocol = '<a href="https://github.com/KimmoZAG/SuperLoad/blob/main/micro/workloads/comparison.md">实验设置</a>'
        else:
            data_name = f"comparison-{slug}.json"
            raw_link = download_link(public_release, "四组原始记录与回放计划 ZIP")
            protocol = (
                '<a href="https://github.com/KimmoZAG/SuperLoad/blob/main/micro/workloads/public-workloads.md">实验设置</a>'
            )

        (assets / data_name).write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
        )
        measurements = summary["measurements"]["buffered"]
        caption = f'{measurements["pairs"]} 对 × {measurements["repeat"]} 轮。'
        if counts := summary.get("counts"):
            window = summary["window_ms"] / 1000
            caption += (
                f'预热后有 {counts["mixed_windows"]:,}/{counts["windows"]:,} 个 '
                f'{window:g} 秒时间窗出现两组请求。'
            )
        if summary.get("max_high_reload_bytes"):
            cap = summary["max_high_reload_bytes"] / (1 << 30)
            caption += f'采用 2026-08-31 单日轨迹，实测高回载量上限为 {cap:g} GiB。'

        charts = arrival_figures(figures, name, f"{title} · {COMPARISON_DESCRIPTION}")
        table_id = "comparison-values" if is_tool_agent else f"comparison-values-{slug}"
        sections.append(
            f'<details class="workload-comparison" id="comparison-{slug}">'
            f'<summary><span class="workload-title">{html.escape(title)}</span>'
            f'<span class="workload-purpose">{html.escape(purpose)}</span></summary>'
            f'<p class="section-lead">{caption}</p>'
            f'{comparison.render_finding(summary)}<div class="figure-stack">{charts}</div>'
            '<details class="comparison-tables"><summary>查看五种方法的逐项数值</summary>'
            f'<div id="{table_id}">{comparison.render_tables(summary)}</div></details>'
            f'<div class="resources"><a href="assets/{data_name}" download>汇总 JSON</a>'
            f'{raw_link}{protocol}</div></details>'
        )
    return "".join(sections)


def load(module, manifest, override):
    if override:
        return (*module.read(override), None)
    release = ResultsRelease.read(manifest)
    with release.unpack(ROOT / "build" / "results") as directory:
        return (*module.read(directory), release)


def download_link(release, label):
    if release is None:
        return ""
    return f'<a href="{html.escape(release.asset_url)}">{html.escape(label)}</a>'


def remove_retired_assets(output):
    figures = tuple(
        f"{name}.{extension}" for name in RETIRED_FIGURES for extension in ("svg", "pdf")
    ) + RETIRED_MIXED_CHARTS
    # The previous site used these exact paths. Other files in a custom output stay in place.
    for directory, filenames in ((output / "assets", RETIRED_ASSETS), (output / "figures", figures)):
        if directory.is_symlink():
            continue
        for name in filenames:
            target = directory / name
            if target.is_file() or target.is_symlink():
                target.unlink(missing_ok=True)


def render_serving(report):
    def cell(value):
        return "—" if value is None else f"{value:,.2f}"

    if report.get("workload") == "bailian-to-c" and report.get("schema_version") == 2:
        labels = {
            "superload": "SuperLoad", "bidaw": "Bidaw", "strata-io": "Strata I/O",
            "vllm-ascend+lmcache": "vllm-ascend+lmcache",
        }
        columns = (
            ("首 token P95（秒）", "ttft_p95_ms", 1000),
            ("生成吞吐（token/s）", "tokens_per_s", 1),
            ("完整响应 P95（秒）", "response_p95_ms", 1000),
            ("平均 TTFT（秒）", "ttft_mean_ms", 1000),
            ("平均完整响应延迟（秒）", "response_mean_ms", 1000),
        )
        head = "".join(f'<th scope="col">{label}</th>' for label, _, _ in columns)
        rows = []
        for key, label in labels.items():
            item = report["metrics"][key]
            cells = "".join(f"<td>{cell(item[field] / scale)}</td>" for _, field, scale in columns)
            rows.append(f'<tr><th scope="row">{label}</th>{cells}</tr>')
        return (
            '<h3>百炼 To-C 生产轨迹回放</h3>'
            '<p class="section-lead">各系统使用单张昇腾 910B2。'
            f'{html.escape(report["model"])}，原生 MLA NZ KV。'
            f'{report["sessions"]} 个会话，{report["warmup_requests"]} 条预热、'
            f'{report["requests_per_replay"]} 条计时请求。</p>'
            f'<div class="table-scroll"><table><thead><tr><th scope="col">系统</th>{head}</tr>'
            f'</thead><tbody>{"".join(rows)}</tbody></table></div>'
        )

    labels = {"superload": "优化后 SuperLoad", "fifo": "FIFO", "chunk-rr": "RR",
              "strata-io": "Strata I/O", "libra": "Libra", "bidaw": "Bidaw"}
    if report.get("workload") == "bailian-to-c":
        def timing_table(metrics, methods):
            rows = []
            for key, label in methods.items():
                item = metrics[key]
                values = (item["tokens_per_s"], item["ttft_p95_ms"] / 1000, item["response_p95_ms"] / 1000)
                rows.append(f'<tr><th scope="row">{label}</th>'
                            + "".join(f"<td>{cell(value)}</td>" for value in values) + "</tr>")
            return (
                '<div class="table-scroll"><table><thead><tr><th scope="col">方法</th>'
                '<th scope="col">生成吞吐（token/s）</th><th scope="col">首 token P95（秒）</th>'
                '<th scope="col">完整响应 P95（秒）</th></tr></thead><tbody>'
                + "".join(rows) + "</tbody></table></div>"
            )

        pair = next(pair for pair in report["async_pairs"] if pair["setting"] == report["strongest_async_fifo_pair"])
        change = pair["improvement_pct"]
        return (
            '<h3>百炼 To-C 生产轨迹回放</h3>'
            f'<p class="section-lead">单卡昇腾 910B2，{html.escape(report["model"])}，原生 MLA NZ KV。'
            f'{report["sessions"]} 个会话，{report["warmup_requests"]} 条预热、'
            f'{report["requests_per_replay"]} 条计时请求。</p>'
            '<h4>六系统原配置</h4><p>五个基线使用同步调度，SuperLoad 使用四请求异步组批。</p>'
            + timing_table(report["metrics"], labels)
            + '<h4>与最强 FIFO 的同配置对照</h4>'
            '<p>双方使用异步调度和相同的分段预填充图。SuperLoad 的首 token P95 '
            f'降低 <strong>{change["ttft_p95_ms"]:.1f}%</strong>，'
            f'吞吐提高 <strong>{change["tokens_per_s"]:.1f}%</strong>，'
            f'完整响应 P95 降低 <strong>{change["response_p95_ms"]:.1f}%</strong>。</p>'
            + timing_table(pair, {"superload": labels["superload"], "fifo": labels["fifo"]})
        )
    title = f'<p class="section-lead">昇腾 910B2，{html.escape(report["model"])}，{report["sessions"]} 个 ShareGPT 会话。'
    if report.get("workload") == "sharegpt-session-resume":
        best = report["best_throughput_baseline"]
        throughput = report["metrics"]["superload"]["tokens_per_s"]
        title = (
            "<h3>ShareGPT 高并发会话恢复</h3>" + title
            + f'{len(report["batches"])} 批共 {report["warmup_requests"]} 条预热、{report["measured_requests"]} 条计时请求，'
            f'会话到达率设为 {report["session_rate"]:g}/s，输出上限为 {report["output_limit"]} token。'
            f'优化后 SuperLoad 达到 <strong>{throughput:,.2f} token/s</strong>，'
            f'比最快基线 {labels[best]} 高 <strong>{report["throughput_gain_pct"]:.1f}%</strong>。</p>'
        )
    else:
        title = (
            "<h3>连续 ShareGPT 会话的变长输出对照</h3>" + title
            + f'每种策略回放 {report["requests_per_replay"]} 条请求，共 {report["repeats"]} 轮。'
            f'输出上限为 {report["output_limit"]} token。</p>'
        )
    headings = ("方法", "吞吐（token/s）", "吞吐（请求/s）", "P95 首 token（ms）", "P95 端到端（ms）")
    head = "".join(f"<th scope=\"col\">{name}</th>" for name in headings)
    rows = []
    for key, label in labels.items():
        item = report["metrics"][key]
        values = [item[key] for key in ("tokens_per_s", "requests_per_s", "ttft_p95_ms", "response_p95_ms")]
        rows.append(f'<tr><th scope="row">{label}</th>' + "".join(f"<td>{cell(v)}</td>" for v in values) + "</tr>")
    return (
        title + f'<div class="table-scroll"><table><thead><tr>{head}</tr></thead><tbody>'
        + "".join(rows) + "</tbody></table></div>"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix-results", type=Path, help="use local problem-validation measurements")
    comparison_input = ap.add_mutually_exclusive_group()
    comparison_input.add_argument("--comparison-results", type=Path, help="use local method-comparison measurements")
    comparison_input.add_argument("--refresh-recompute-figures", action="store_true",
                                  help="regenerate the archived recompute figures from the pinned measurements and exit")
    comparison_input.add_argument("--refresh-experiment-figures", action="store_true",
                                  help="regenerate the archived figures that use pinned Releases and exit")
    ap.add_argument("--vllm-results", type=Path, help="use a directory with an end-to-end serving summary")
    ap.add_argument("--output", type=Path, default=ROOT / "build" / "site")
    args = ap.parse_args()
    if args.refresh_experiment_figures and args.prefix_results:
        ap.error("--refresh-experiment-figures uses the pinned prefix results")
    compare_plan, compare_runs, compare_release = load(
        comparison, WORKLOADS / "comparison-results-release.json", args.comparison_results,
    )
    direct = compare_runs["direct"]
    recompute_pairs = recompute.paired_latencies(direct)
    workload_figures = WORKLOADS / "figures"
    if args.refresh_recompute_figures:
        workload_figures.mkdir(parents=True, exist_ok=True)
        recompute.render(recompute_pairs, len(direct["trials"]), workload_figures)
        print(f"Updated recompute figures in {workload_figures}")
        return

    plan, runs, release = load(prefix, CONTENTION / "prefix-results-release.json", args.prefix_results)
    summary = prefix.summarize(plan, runs)
    compare_summary = comparison.summarize(compare_plan, compare_runs, include_methods=COMPARISON_METHODS)
    comparisons, public_release = load_comparison_workloads(compare_summary)
    if args.refresh_experiment_figures:
        workload_figures.mkdir(parents=True, exist_ok=True)
        prefix.render(summary, runs, CONTENTION / "figures")
        for slug, workload in comparisons.items():
            comparison.render(workload, workload_figures, comparison_figure_name(slug))
        recompute.render(recompute_pairs, len(direct["trials"]), workload_figures)
        print(f"Updated Release-based figures in {CONTENTION / 'figures'} and {workload_figures}")
        return

    serving_dir = args.vllm_results or PUBLISHED_RESULTS
    serving_summary = json.loads((serving_dir / "summary.json").read_bytes())
    figures = args.output / "figures"
    published_figures = publish_experiment_figures(figures)
    if args.prefix_results:
        prefix.render(summary, runs, figures)
    if args.comparison_results:
        comparison.render(compare_summary, figures, comparison_figure_name(TOOL_AGENT))
        recompute.render(recompute_pairs, len(direct["trials"]), figures)

    assets = args.output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(STATIC / "style.css", assets / "style.css")
    serving_archive = assets / "vllm-measurements.zip"
    matched_replays = serving_summary.get("workload") == "bailian-to-c" and serving_summary.get("schema_version") == 2
    serving_source = serving_dir / ("matched-replays.zip" if matched_replays else "measurements.zip")
    archive_link = ""
    if serving_source.is_file():
        shutil.copyfile(serving_source, serving_archive)
        archive_link = '<a href="assets/vllm-measurements.zip" download>逐请求实测记录</a>'
    else:
        serving_archive.unlink(missing_ok=True)
    shutil.copyfile(READ_ABLATION / "conditions.csv", assets / "read-priority-conditions.csv")
    for name, data in (
        ("prefix-summary", summary), ("vllm-summary", serving_summary),
    ):
        (assets / f"{name}.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
        )
    template = (STATIC / "index.html").read_text(encoding="utf-8")
    workloads = render_comparison_workloads(figures, assets, comparisons, compare_release, public_release)
    cohort = compare_summary["measurements"]["direct"]
    experiment_size = f'{cohort["pairs"]} 对请求 × {cohort["repeat"]} 轮'
    prefix_chart = figure(figures, "tool-agent-prefix", "两组请求的共现率与低回载量组就绪延迟")
    recompute_chart = figure(
        figures, "recompute-crossover", "低回载量组的回载延迟实测分布和跨过 prefill 参考值的配对比例",
        note=(
            f'<span class="figure-note">虚线标出 ThunderServe 的 {recompute.REFERENCE_MS} ms 外部 prefill 参考值。'
            '表 5 的非分离式基线处理 1,024-token 输入。两个实例分别用 4 张 A40 和 4 张 RTX 3090 Ti，各运行一个 LLaMA-30B 副本。'
            '<a href="https://proceedings.mlsys.org/paper_files/paper/2025/file/'
            'c2a0e26dd9ee7d57e92bb1c24b39659a-Paper-Conference.pdf">ThunderServe · 表 5</a></span>'
        ),
    )
    overview = render_overview((ROOT / "overview.md").read_text(encoding="utf-8"),
                               published_figures=published_figures)
    references = render_overview((ROOT / "docs" / "references.md").read_text(encoding="utf-8"))
    report = (template.replace("@@POSTER_RESULTS@@", render_poster_results(compare_summary))
              .replace("@@OVERVIEW@@", overview)
              .replace("@@REFERENCES@@", references)
              .replace("@@MOTIVATION@@", recompute.render_card(recompute_pairs))
              .replace("@@RECOMPUTE_CROSSOVER@@", recompute_chart)
              .replace("@@PREFIX_RESULTS@@", prefix_chart)
              .replace("@@LOW_RELOAD_RANGE@@", LOW_RELOAD_RANGE)
              .replace("@@HIGH_RELOAD_RANGE@@", HIGH_RELOAD_RANGE)
              .replace("@@COMPARISON_WORKLOADS@@", workloads)
              .replace("@@EXPERIMENT_SIZE@@", experiment_size)
              .replace("@@VLLM_SERVING@@", render_serving(serving_summary))
              .replace("@@VLLM_ARCHIVE@@", archive_link)
              .replace("@@PREFIX_DOWNLOAD@@", download_link(release, "问题验证原始 ZIP")))
    (args.output / "index.html").write_text(report, encoding="utf-8")
    remove_retired_assets(args.output)
    print(f"Built {args.output / 'index.html'} and Agent prefix comparison figures")


if __name__ == "__main__":
    main()
