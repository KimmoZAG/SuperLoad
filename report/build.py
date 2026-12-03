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
import vllm_comparison
from release_data import ResultsRelease


STATIC = HERE / "static"
MACRO_RESULTS = ROOT / "macro" / "results"
WORKLOADS = ROOT / "micro" / "workloads"
COMPARISON_WORKLOADS = {
    "mooncake-tool-agent": (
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
COMPARISON_DESCRIPTION = "六种方法在三种 I/O 与主机缓冲配置下的 HBM 就绪 P95 及双请求吞吐"
RETIRED_ASSETS = ("report.js", "summary.json", "mixed-results.csv", "direct-ablation-summary.json")
RETIRED_FIGURES = (
    "interactive-prefix-performance", "sparse-decode-performance",
    "latency-ecdf", "mechanism-ablation", "roce-stages",
    *(f"direct-io-ablation-{gap}ms{suffix}" for gap in (0, 25) for suffix in ("", "-mobile")),
    "vllm-chunk-comparison", "vllm-chunk-comparison-mobile",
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


def render_comparison_workloads(figures, assets, tool_agent, tool_agent_release, public_results, public_release):
    sections = []
    for slug, (title, purpose) in COMPARISON_WORKLOADS.items():
        is_tool_agent = slug == "mooncake-tool-agent"
        if is_tool_agent:
            summary = tool_agent
            name = "method-comparison"
            data_name = "comparison-summary.json"
            raw_link = download_link(tool_agent_release, "原始记录与回放计划")
            protocol = '<a href="https://github.com/KimmoZAG/SuperLoad/blob/main/micro/workloads/comparison.md">实验设置</a>'
        else:
            plan, runs = comparison.read(public_results / slug, workload="public-prefix-comparison")
            if plan["source"] != slug:
                raise ValueError(f"unexpected workload source in {slug}")
            summary = comparison.summarize(plan, runs)
            name = f"method-comparison-{slug}"
            data_name = f"comparison-{slug}.json"
            raw_link = download_link(public_release, "四组原始记录与回放计划 ZIP")
            protocol = (
                '<a href="https://github.com/KimmoZAG/SuperLoad/blob/main/micro/workloads/public-workloads.md">实验设置</a>'
            )

        comparison.render(summary, figures, name)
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
            '<details class="comparison-tables"><summary>查看六种方法的逐项数值</summary>'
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix-results", type=Path, help="use local problem-validation measurements")
    ap.add_argument("--comparison-results", type=Path, help="use local method-comparison measurements")
    ap.add_argument("--vllm-results", type=Path, help="use local vLLM-Ascend measurements")
    ap.add_argument("--output", type=Path, default=ROOT / "build" / "site")
    args = ap.parse_args()
    plan, runs, release = load(prefix, ROOT / "micro/contention/prefix-results-release.json", args.prefix_results)
    compare_plan, compare_runs, compare_release = load(
        comparison, WORKLOADS / "comparison-results-release.json", args.comparison_results,
    )
    summary = prefix.summarize(plan, runs)
    compare_summary = comparison.summarize(compare_plan, compare_runs)
    chunk_archive = MACRO_RESULTS / "vllm-variable-2026-11-30" / "measurements.zip"
    chunk_summary = vllm_comparison.read_chunk_comparison(chunk_archive)
    if args.vllm_results:
        serving_plan, serving_runs = vllm_comparison.read(args.vllm_results)
        serving_summary = vllm_comparison.summarize_report(serving_plan, serving_runs)
    else:
        serving_summary = vllm_comparison.variable_serving_report(chunk_summary)
    figures = args.output / "figures"
    prefix.render(summary, runs, figures)
    vllm_comparison.render(serving_summary, figures)
    connector_dir = MACRO_RESULTS / "vllm-six-methods-1-token-2026-12-03"
    connector_report = json.loads((connector_dir / "summary.json").read_bytes())
    vllm_comparison.render_connectors(connector_report, figures)
    direct = compare_runs["direct"]
    recompute_pairs = recompute.paired_latencies(direct)
    recompute.render(recompute_pairs, len(direct["trials"]), figures)

    assets = args.output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(STATIC / "style.css", assets / "style.css")
    shutil.copyfile(chunk_archive, assets / "vllm-chunks-measurements.zip")
    shutil.copyfile(connector_dir / "measurements.zip", assets / "vllm-connector-measurements.zip")
    unified = MACRO_RESULTS / "vllm-six-methods-16-token-2026-12-03"
    shutil.copyfile(unified / "measurements.zip", assets / "vllm-six-methods-16-token-measurements.zip")
    shutil.copyfile(unified / "summary.json", assets / "vllm-six-methods-16-token-summary.json")
    read_ablation = ROOT / "micro" / "ablations" / "read-priority"
    for ext in ("png", "pdf"):
        shutil.copyfile(read_ablation / f"read-priority.{ext}", figures / f"read-priority-ablation.{ext}")
    shutil.copyfile(read_ablation / "conditions.csv", assets / "read-priority-conditions.csv")
    for name, data in (
        ("prefix-summary", summary), ("vllm-summary", serving_summary),
        ("vllm-chunks-summary", chunk_summary),
    ):
        (assets / f"{name}.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
        )
    template = (STATIC / "index.html").read_text(encoding="utf-8")
    public_release = ResultsRelease.read(WORKLOADS / "public-workloads-results-release.json")
    with public_release.unpack(ROOT / "build" / "results") as public_results:
        workloads = render_comparison_workloads(
            figures, assets, compare_summary, compare_release, public_results, public_release,
        )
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
    overview = render_overview((ROOT / "overview.md").read_text(encoding="utf-8"))
    references = render_overview((ROOT / "docs" / "references.md").read_text(encoding="utf-8"))
    serving_chart = figure(
        figures, "vllm-ascend-serving", "逐请求首 token 中位数与逐轮生成吞吐，高回载量请求标注相对 FIFO 的变化",
        note=('<span class="figure-note">第一幅图按计划到达时刻与回载量标注请求，高亮行是最先到达的高回载量请求。'
              '带符号的标注为 SuperLoad 相对 FIFO 的变化。第二幅图空心点为单轮，'
              '实心点为合并各轮后按总时间计算的吞吐。</span>'),
    )
    rounds = serving_summary["metrics"]["fifo"]["rounds"]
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
              .replace("@@VLLM_SIZE@@", f'{len(serving_summary["per_request"])} 条 ShareGPT 会话 × {rounds} 轮／策略')
              .replace("@@VLLM_FINDINGS@@", vllm_comparison.render_findings(serving_summary))
              .replace("@@VLLM_FIGURE@@", serving_chart)
              .replace("@@VLLM_CONNECTOR_FIGURE@@", figure(
                  figures, "vllm-connector-ttft", "SuperLoad、FIFO、Round Robin、Bidaw Disk-HRRN、Strata I/O 和 Libra 的首 token 延迟",
                  note=('<span class="figure-note">第一幅图为 9–27 MiB 回载组的 P95。其余三幅图分别为 '
                        '144、162、180 MiB 请求在六轮中的中位数。横轴为首 token 延迟，越短越好。</span>'),
                  inline=False))
              .replace("@@PREFIX_DOWNLOAD@@", download_link(release, "问题验证原始 ZIP")))
    (args.output / "index.html").write_text(report, encoding="utf-8")
    remove_retired_assets(args.output)
    print(f"Built {args.output / 'index.html'} and Agent prefix comparison figures")


if __name__ == "__main__":
    main()
