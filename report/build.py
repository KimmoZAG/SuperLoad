"""Build the Agent prefix report from the pinned measurement Releases."""

import argparse
import html
import json
import shutil
from base64 import b64encode
from pathlib import Path

import comparison
from figures import HIGH_RELOAD_RANGE, LOW_RELOAD_RANGE
from overview import render_overview, render_poster_results
import prefix
import recompute
import vllm_comparison
from release_data import ResultsRelease


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATIC = HERE / "static"
PUBLIC_RESULTS = HERE / "results" / "public-workloads-2026-11-29"
PUBLIC_WORKLOADS = {
    "mooncake-conversation": "Mooncake Conversation",
    "qwen-to-b": "百炼 To-B API 自动化",
    "qwen-to-c": "百炼 To-C 交互聊天",
    "freeinference": "FreeInference 编程与助手 Agent",
}
COMPARISON_DESCRIPTION = "六种方法在三种 I/O 与主机缓冲配置下的 HBM 就绪 P95 及双请求吞吐"
RETIRED_ASSETS = ("report.js", "summary.json", "mixed-results.csv", "direct-ablation-summary.json")
RETIRED_FIGURES = (
    "interactive-prefix-performance", "sparse-decode-performance",
    "latency-ecdf", "mechanism-ablation", "roce-stages",
    *(f"direct-io-ablation-{gap}ms{suffix}" for gap in (0, 25) for suffix in ("", "-mobile")),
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


def arrival_figures(directory, name, description, *, inline=True):
    return "".join(
        f'<article id="{name}-{gap}ms"><h3>{comparison.GAPS[gap]}</h3>'
        + figure(directory, f"{name}-{gap}ms", f"{comparison.GAPS[gap]} · {description}", inline=inline)
        + "</article>"
        for gap in (25, 0)
    )


def render_public_workloads(figures, assets):
    sections = []
    for slug, title in PUBLIC_WORKLOADS.items():
        plan, runs = comparison.read(PUBLIC_RESULTS / slug, workload="public-prefix-comparison")
        if plan["source"] != slug:
            raise ValueError(f"unexpected workload source in {slug}")
        summary = comparison.summarize(plan, runs)
        name = f"method-comparison-{slug}"
        comparison.render(summary, figures, name)
        data_name = f"comparison-{slug}.json"
        (assets / data_name).write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
        )
        measurements = summary["measurements"]["buffered"]
        counts = summary["counts"]
        sample = f'{measurements["pairs"]} 对 × {measurements["repeat"]} 轮'
        window = summary["window_ms"] / 1000
        note = ""
        if summary.get("max_high_reload_bytes"):
            cap = summary["max_high_reload_bytes"] / (1 << 30)
            note = f' 使用 2026-08-31 单日轨迹，高回载量组实测上限为 {cap:g} GiB。'
        caption = (
            f'{sample}。在预热后的 {window:g} 秒时间窗中有 '
            f'{counts["mixed_windows"]:,}/{counts["windows"]:,} 个窗口出现两组请求。{note}'
        )
        charts = arrival_figures(figures, name, f"{title} · {COMPARISON_DESCRIPTION}", inline=False)
        sections.append(
            f'<details class="workload-comparison" id="comparison-{slug}">'
            f'<summary>{html.escape(title)}</summary><p class="section-lead">{caption}</p>'
            f'{comparison.render_finding(summary)}<div class="figure-stack">{charts}</div>'
            '<details class="comparison-tables"><summary>查看六种方法的逐项数值</summary>'
            f'{comparison.render_tables(summary)}</details>'
            f'<div class="resources"><a href="assets/{data_name}" download>汇总 JSON</a>'
            '<a href="https://github.com/KimmoZAG/SuperLoad/tree/main/'
            f'report/results/public-workloads-2026-11-29/{slug}">原始记录与回放计划</a></div></details>'
        )
    return "".join(sections)


def load(module, manifest, override):
    if override:
        return (*module.read(override), None)
    release = ResultsRelease.read(HERE / manifest)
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
    plan, runs, release = load(prefix, "prefix-results-release.json", args.prefix_results)
    compare_plan, compare_runs, compare_release = load(
        comparison, "comparison-results-release.json", args.comparison_results,
    )
    serving_plan, serving_runs, serving_release = load(vllm_comparison, "vllm-results-release.json", args.vllm_results)
    summary = prefix.summarize(plan, runs)
    compare_summary = comparison.summarize(compare_plan, compare_runs)
    serving_summary = vllm_comparison.summarize_report(serving_plan, serving_runs)
    figures = args.output / "figures"
    prefix.render(summary, runs, figures)
    comparison.render(compare_summary, figures)
    vllm_comparison.render(serving_summary, figures)
    direct = compare_runs["direct"]
    recompute_pairs = recompute.paired_latencies(direct)
    recompute.render(recompute_pairs, len(direct["trials"]), figures)

    assets = args.output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(STATIC / "style.css", assets / "style.css")
    for name, data in (
        ("prefix-summary", summary), ("comparison-summary", compare_summary), ("vllm-summary", serving_summary),
    ):
        (assets / f"{name}.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
        )
    template = (STATIC / "index.html").read_text(encoding="utf-8")
    charts = arrival_figures(figures, "method-comparison", f"Mooncake Tool & Agent · {COMPARISON_DESCRIPTION}")
    public_workloads = render_public_workloads(figures, assets)
    cohort = compare_summary["measurements"]["direct"]
    experiment_size = f'{cohort["pairs"]} 对请求 × {cohort["repeat"]} 轮'
    prefix_chart = figure(figures, "tool-agent-prefix", "两组请求的共现率与低回载量组就绪延迟")
    recompute_chart = figure(
        figures, "recompute-crossover", "低回载量组的回载延迟实测分布与重算参考时间下的配对比例",
        note=(
            f'<span class="figure-note">虚线为外部 prefill 参考 {recompute.REFERENCE_MS} ms'
            '（LLaMA-30B，4 张 A40，1,024 tokens）。'
            '<a href="https://proceedings.mlsys.org/paper_files/paper/2025/file/'
            'c2a0e26dd9ee7d57e92bb1c24b39659a-Paper-Conference.pdf">ThunderServe · 表 5</a></span>'
        ),
    )
    overview = render_overview((ROOT / "overview.md").read_text(encoding="utf-8"))
    references = render_overview((ROOT / "docs" / "references.md").read_text(encoding="utf-8"))
    serving_chart = figure(
        figures, "vllm-ascend-serving", "逐请求首 token 延迟与逐轮生成吞吐，棕色行标出最先到达的高回载量请求",
        note=('<span class="figure-note">第一幅图按计划到达时刻与回载量标注请求。第二幅图空心点为单轮，'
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
              .replace("@@COMPARISON@@", charts)
              .replace("@@PUBLIC_WORKLOADS@@", public_workloads)
              .replace("@@COMPARISON_FINDING@@", comparison.render_finding(compare_summary))
              .replace("@@EXPERIMENT_SIZE@@", experiment_size)
              .replace("@@COMPARISON_TABLES@@", comparison.render_tables(compare_summary))
              .replace("@@VLLM_SIZE@@", f'{len(serving_plan["requests"])} 条 ShareGPT 会话 × {rounds} 轮／策略')
              .replace("@@VLLM_FINDINGS@@", vllm_comparison.render_findings(serving_summary))
              .replace("@@VLLM_FIGURE@@", serving_chart)
              .replace("@@VLLM_TABLE@@", vllm_comparison.render_table(serving_summary))
              .replace("@@VLLM_DOWNLOAD@@", download_link(serving_release, "vLLM-Ascend 原始数据 ZIP"))
              .replace("@@PREFIX_DOWNLOAD@@", download_link(release, "问题验证原始 ZIP"))
              .replace("@@COMPARISON_DOWNLOAD@@", download_link(compare_release, "对照原始 ZIP")))
    (args.output / "index.html").write_text(report, encoding="utf-8")
    remove_retired_assets(args.output)
    print(f"Built {args.output / 'index.html'} and Agent prefix comparison figures")


if __name__ == "__main__":
    main()
