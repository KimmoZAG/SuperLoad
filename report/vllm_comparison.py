"""Figures and tables for the vLLM-Ascend serving comparison."""

from figures import MUTED, panel_title, save
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from vllm_data import read, read_chunk_comparison, summarize_report


METHODS = {"fifo": ("FIFO", "#53616D", "o"), "superload": ("SuperLoad", "#00746D", "D")}
TRADEOFF = "#91491D"
SUMMARY_METRICS = (
    ("low_ttft_p95_ms", "低回载量组首 token P95", "ms"),
    ("high_ttft_p95_ms", "高回载量组首 token P95", "ms"),
    ("output_tokens_per_s", "生成吞吐", "token/s"),
)


def first_high(report):
    return min((row for row in report["per_request"] if row["group"] == "high"),
               key=lambda row: row["arrival_ms"])


def latency_change(request):
    values = request["median_ttft_ms"]
    return round(values["superload"] - values["fifo"], 2)


def delta_label(delta):
    return f"{delta:+,.2f} ms".replace("-", "−") if delta else "0.00 ms"


def render(report, output):
    requests = report["per_request"]
    lead = first_high(report)
    leader = requests.index(lead)
    lead_slower = latency_change(lead) > 0
    lead_color = TRADEOFF if lead_slower else MUTED
    latest = max(max(row["median_ttft_ms"].values()) for row in requests)
    for mobile in (False, True):
        if mobile:
            fig, (ttft, throughput) = plt.subplots(2, 1, figsize=(5.25, 6.35),
                                                    gridspec_kw={"height_ratios": [3, 1]})
            fig.subplots_adjust(left=.275, right=.96, bottom=.20, top=.92, hspace=.55)
        else:
            fig, (ttft, throughput) = plt.subplots(1, 2, figsize=(10.6, 4.6),
                                                    gridspec_kw={"width_ratios": [1.6, 1]})
            fig.subplots_adjust(left=.135, right=.97, bottom=.22, top=.87, wspace=.35)
        panel_title(ttft, "a", "First token by request")
        ttft.axhspan(leader - .45, leader + .45, facecolor="#F6EBDF" if lead_slower else "#EDF0F2", zorder=1)
        for index, request in enumerate(requests):
            values = request["median_ttft_ms"]
            ttft.plot([values["fifo"], values["superload"]], [index, index],
                      color=lead_color if index == leader else "#A3ADB0", linewidth=1.25)
            for method, (_, color, shape) in METHODS.items():
                ttft.scatter(values[method], index, color=color, marker=shape, s=30, zorder=3)
            if request["group"] == "high":
                delta = latency_change(request)
                color = TRADEOFF if delta > 0 else METHODS["superload"][1] if delta < 0 else MUTED
                ttft.annotate(delta_label(delta), (max(values.values()), index), xytext=(6, 0),
                              textcoords="offset points", va="center", fontsize=8.4 if mobile else 8,
                              color=color, weight="semibold" if index == leader else "normal")
        ttft.set_yticks(range(len(requests)), [f'{row["arrival_ms"]:g} ms · {row["mib"]:g} MiB' for row in requests],
                       fontsize=9.5 if mobile else 8)
        ttft.get_yticklabels()[leader].set_color(lead_color)
        ttft.get_yticklabels()[leader].set_fontweight("bold")
        ttft.set_ylim(len(requests) - .5, -.5)
        ttft.set_xlim(0, latest * (1.32 if mobile else 1.24))
        ttft.xaxis.set_major_locator(MaxNLocator(4 if mobile else 5))
        ttft.set_xlabel("Median first-token latency (ms)\n← Lower is better" if mobile
                        else "Median first-token latency (ms)  ← Lower is better")

        panel_title(throughput, "b", "Generation throughput")
        for index, (method, (_, color, shape)) in enumerate(METHODS.items()):
            samples = report["throughput_by_round"][method]
            offsets = [(n - (len(samples) - 1) / 2) * .075 for n in range(len(samples))]
            throughput.scatter(samples, [index + offset for offset in offsets],
                               edgecolors=color, facecolors="white", marker=shape, s=28, zorder=3)
            throughput.scatter(report["metrics"][method]["output_tokens_per_s"], index,
                               color=color, marker=shape, s=45, zorder=4)
        throughput.set_yticks(range(len(METHODS)), [title for title, _, _ in METHODS.values()],
                              fontsize=9.5 if mobile else 8)
        throughput.set_ylim(len(METHODS) - .45, -.55)
        throughput.xaxis.set_major_locator(MaxNLocator(4))
        throughput.set_xlabel("Output tokens/s  ·  Higher is better →")
        for axis in (ttft, throughput):
            axis.grid(axis="x")
            axis.tick_params(axis="y", length=0)

        handles = [Line2D([], [], marker=shape, color=color, linestyle="none", label=title)
                   for title, color, shape in METHODS.values()]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .065 if mobile else .073),
                   ncol=2, frameon=False, fontsize=8.5)
        rounds = report["metrics"]["fifo"]["rounds"]
        note = f"ShareGPT · Qwen2.5-3B-Instruct · Ascend 910B2 · {rounds} rounds per policy"
        fig.text(.5, .035, note, ha="center", color=MUTED, fontsize=7.4 if mobile else 8.3)
        save(fig, output, "vllm-ascend-serving-mobile" if mobile else "vllm-ascend-serving", pdf=not mobile)


def render_findings(report):
    fifo, optimized = (report["metrics"][name] for name in METHODS)
    cards = []
    for key, label, unit in SUMMARY_METRICS:
        before, after = fifo[key], optimized[key]
        percent = round((after / before - 1) * 100, 1)
        direction = "上升" if percent > 0 else "下降"
        change = f"{direction} {abs(percent):.1f}%" if percent else "持平"
        cards.append(
            f'<div><p>{label}</p><strong>{before:,.2f} → {after:,.2f} <small>{unit}</small></strong>'
            f'<span>{change}</span></div>'
        )
    return '<div class="serving-effects">' + "".join(cards) + '</div>'


def render_request_changes(report):
    earliest = first_high(report)
    changes = []
    for request in report["per_request"]:
        if request["group"] != "high":
            continue
        arrival = "最先到达的" if request is earliest else f'计划在 {request["arrival_ms"]:g} ms 到达的'
        delta = latency_change(request)
        direction = "更晚" if delta > 0 else "更早" if delta < 0 else "持平"
        changes.append(f'{arrival} {request["mib"]:g} MiB 请求 <strong>{delta_label(delta)}</strong>（{direction}）')
    return (
        '<p class="serving-request-note">相对 FIFO，高回载量请求的首 token 中位数变化分别为 '
        + '，'.join(changes) + '。</p>'
    )


def render_table(report):
    fifo, optimized = (report["metrics"][name] for name in METHODS)
    rows = []
    for key, label, unit in (*SUMMARY_METRICS, ("ttft_p95_ms", "全部请求首 token P95", "ms")):
        before, after = fifo[key], optimized[key]
        rows.append(
            f'<tr><th scope="row">{label}</th><td>{before:,.2f}</td><td>{after:,.2f}</td>'
            f'<td>{unit}</td><td>{after / before - 1:+.1%}</td></tr>'
        )
    return (
        '<div class="table-scroll serving-table" tabindex="0" role="region" aria-label="vLLM 实测表"><table>'
        '<thead><tr><th scope="col">指标</th><th scope="col">FIFO</th><th scope="col">SuperLoad</th>'
        f'<th scope="col">单位</th><th scope="col">变化</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


CHUNK_METHODS = {
    "fifo": ("FIFO · 2 pages", "FIFO，固定 2 页", "#53616D"),
    "fixed": ("SuperLoad · 2 pages", "SuperLoad，固定 2 页", "#0072B2"),
    "fixed8": ("SuperLoad · 8 pages", "SuperLoad，固定 8 页", "#B26A00"),
    "variable": ("SuperLoad · 2/8/28", "SuperLoad，变块 2/8/28 页", "#00746D"),
}


def render_chunks(report, output):
    metrics = (
        ("low_ttft_p95_ms", "Low-volume TTFT P95", "First-token latency (ms)\n← Lower is better"),
        ("high_ttft_p95_ms", "High-volume TTFT P95", "First-token latency (ms)\n← Lower is better"),
        ("output_tokens_per_s", "Generation throughput", "Output tokens/s\nHigher is better →"),
    )
    for mobile in (False, True):
        if mobile:
            fig, axes = plt.subplots(3, 1, figsize=(5.4, 10))
            fig.subplots_adjust(left=.32, right=.96, top=.94, bottom=.17, hspace=.75)
        else:
            fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.4), sharey=True)
            fig.subplots_adjust(left=.20, right=.975, top=.86, bottom=.25, wspace=.32)
        for column, (key, title, label) in enumerate(metrics):
            axis = axes[column]
            panel_title(axis, chr(ord("a") + column), title)
            for row, (name, (_, _, color)) in enumerate(CHUNK_METHODS.items()):
                values = [trial[key] for trial in report["per_round"][name]]
                offsets = [row + (index - (len(values) - 1) / 2) * .065 for index in range(len(values))]
                axis.hlines(row, min(values), max(values), color=color, alpha=.5)
                axis.scatter(values, offsets, facecolors="white", edgecolors=color, s=26, zorder=3)
                axis.scatter(report["metrics"][name][key], row, color=color, marker="D", s=42, zorder=4)
            axis.set_yticks(range(len(CHUNK_METHODS)), [value[0] for value in CHUNK_METHODS.values()], fontsize=9)
            axis.set_ylim(len(CHUNK_METHODS) - .5, -.5)
            upper = max(trial[key] for trials in report["per_round"].values() for trial in trials)
            axis.set_xlim(0, upper * 1.12)
            axis.xaxis.set_major_locator(MaxNLocator(4))
            axis.set_xlabel(label)
            axis.grid(axis="x")
            axis.tick_params(axis="y", length=0)
        handles = [
            Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=MUTED,
                   linestyle="none", label="One round"),
            Line2D([], [], marker="D", color=MUTED, linestyle="none", label="Six-round aggregate"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .05),
                   ncol=2, frameon=False, fontsize=8.5)
        fig.text(.5, .025, "ShareGPT · Qwen2.5-3B · Ascend 910B2 · Direct I/O · 378 MiB host pool",
                 ha="center", color=MUTED, fontsize=7.2 if mobile else 8.3)
        save(fig, output, "vllm-chunk-comparison-mobile" if mobile else "vllm-chunk-comparison", pdf=not mobile)


def render_chunk_table(report):
    rows = []
    for name, (_, title, _) in CHUNK_METHODS.items():
        metrics = report["metrics"][name]
        cells = "".join(f'<td>{metrics[key]:,.2f}</td>' for key, _, _ in SUMMARY_METRICS)
        rows.append(f'<tr><th scope="row">{title}</th>{cells}</tr>')
    return (
        '<div class="table-scroll serving-table" tabindex="0" role="region" aria-label="vLLM 分块粒度实测表"><table>'
        '<thead><tr><th scope="col">配置</th><th scope="col">低回载量首 token P95（ms）</th>'
        '<th scope="col">高回载量首 token P95（ms）</th><th scope="col">生成吞吐（token/s）</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )
