"""Figures for the vLLM-Ascend serving comparison."""

from figures import MUTED, panel_title, save
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from macro.vllm_data import read, read_chunk_comparison, summarize_report, variable_serving_report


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


def render_connectors(report, output):
    methods = {
        "superload": "SuperLoad", "fifo": "FIFO", "chunk-rr": "Round Robin", "bidaw": "Bidaw Disk-HRRN",
        "strata-io": "Strata I/O", "libra": "Libra",
    }
    metrics = report["metrics"]
    methods = {method: name for method, name in methods.items() if method in metrics}
    panels = [("9–27 MiB reloads", "Group P95", {m: metrics[m]["low_ttft_p95_ms"] for m in methods})]
    for row in sorted(report["per_request"], key=lambda item: item["arrival_ms"]):
        if row["group"] == "high":
            panels.append((f'{row["mib"]:g} MiB reload', f'Median · arrival {row["arrival_ms"]:g} ms',
                           row["median_ttft_ms"]))
    limit = max(value for _, _, panel in panels for value in panel.values()) / 1000
    for mobile in (False, True):
        if mobile:
            fig, axes = plt.subplots(len(panels), 1, figsize=(5.1, 2.25 * len(panels)), sharex=True)
            fig.subplots_adjust(left=.28, right=.95, bottom=.06, top=.94, hspace=.63)
        else:
            fig, axes = plt.subplots(1, len(panels), figsize=(11.8, 3.1), sharey=True)
            fig.subplots_adjust(left=.12, right=.99, bottom=.21, top=.77, wspace=.16)
        for i, (axis, (title, subtitle, panel)) in enumerate(zip(axes, panels)):
            axis.set_title(title, loc="left", fontsize=12, pad=22)
            axis.text(0, 1.035, subtitle, transform=axis.transAxes, color=MUTED, fontsize=9.6)
            for j, method in enumerate(methods):
                seconds = panel[method] / 1000
                color = METHODS["superload"][1] if method == "superload" else "#829399"
                axis.barh(j, seconds, height=.56, color=color, zorder=2)
                axis.annotate(f"{seconds:.3f}", (seconds, j), xytext=(4, 0),
                              textcoords="offset points", va="center", fontsize=9,
                              weight="bold" if method == "superload" else "normal")
            axis.set_xlim(0, limit * 1.32)
            axis.set_ylim(len(methods) - .45, -.6)
            axis.set_yticks(range(len(methods)), list(methods.values()))
            axis.tick_params(axis="y", length=0)
            axis.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
            axis.grid(axis="x")
            if axis.get_yticklabels():
                axis.get_yticklabels()[0].set_fontweight("bold")
        fig.supxlabel("Time to first token (s)   ·   Lower is better", y=.015, fontsize=10)
        save(fig, output, "vllm-connector-ttft-mobile" if mobile else "vllm-connector-ttft", pdf=not mobile)
