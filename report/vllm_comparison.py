"""Figures and tables for the vLLM-Ascend serving comparison."""

from figures import MUTED, panel_title, save
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from vllm_data import read, summarize_report


METHODS = {"fifo": ("FIFO", "#53616D", "o"), "superload": ("SuperLoad", "#00746D", "D")}
TRADEOFF = "#91491D"


def first_high(report):
    return min((row for row in report["per_request"] if row["group"] == "high"),
               key=lambda row: row["arrival_ms"])


def render(report, output):
    requests = report["per_request"]
    lead = first_high(report)
    leader = requests.index(lead)
    for mobile in (False, True):
        if mobile:
            fig, (ttft, throughput) = plt.subplots(2, 1, figsize=(5.25, 6),
                                                    gridspec_kw={"height_ratios": [3, 1]})
            fig.subplots_adjust(left=.275, right=.96, bottom=.16, top=.92, hspace=.55)
        else:
            fig, (ttft, throughput) = plt.subplots(1, 2, figsize=(10.6, 4.6),
                                                    gridspec_kw={"width_ratios": [1.6, 1]})
            fig.subplots_adjust(left=.135, right=.97, bottom=.22, top=.87, wspace=.35)
        panel_title(ttft, "a", "First token by request")
        ttft.axhspan(leader - .45, leader + .45, facecolor="#F6EBDF", zorder=1)
        for index, request in enumerate(requests):
            values = request["median_ttft_ms"]
            ttft.plot([values["fifo"], values["superload"]], [index, index],
                      color=TRADEOFF if index == leader else "#A3ADB0", linewidth=1.25)
            for method, (_, color, shape) in METHODS.items():
                ttft.scatter(values[method], index, color=color, marker=shape, s=30, zorder=3)
        ttft.set_yticks(range(len(requests)), [f'{row["arrival_ms"]:g} ms · {row["mib"]:g} MiB' for row in requests],
                       fontsize=9.5 if mobile else 8)
        ttft.get_yticklabels()[leader].set_color(TRADEOFF)
        ttft.get_yticklabels()[leader].set_fontweight("bold")
        ttft.set_ylim(len(requests) - .5, -.5)
        ttft.set_xlim(0, max(max(row["median_ttft_ms"].values()) for row in requests) * 1.08)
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
    low_before, low_after = fifo["low_ttft_p95_ms"], optimized["low_ttft_p95_ms"]
    leader = first_high(report)
    before, after = leader["median_ttft_ms"]["fifo"], leader["median_ttft_ms"]["superload"]
    return (
        '<div class="serving-effects">'
        '<div><p>低回载量组首 token P95</p>'
        f'<strong>{low_before:,.2f} → {low_after:,.2f} <small>ms</small></strong>'
        f'<span>下降 {(1 - low_after / low_before):.1%}</span></div>'
        '<div class="serving-cost"><p>最先到达的高回载量请求 · 首 token 中位数</p>'
        f'<strong>{before:,.2f} → {after:,.2f} <small>ms</small></strong>'
        f'<span>这条 {leader["mib"]:g} MiB 请求多等了 {after - before:,.2f} ms。'
        '后到的低回载量请求在它完成前获得回载机会。</span></div>'
        '</div>'
    )


def render_table(report):
    fifo, optimized = (report["metrics"][name] for name in METHODS)
    rows = []
    for key, label, unit in (
        ("low_ttft_p95_ms", "低回载量组首 token P95", "ms"),
        ("high_ttft_p95_ms", "高回载量组首 token P95", "ms"),
        ("ttft_p95_ms", "全部请求首 token P95", "ms"),
        ("output_tokens_per_s", "生成吞吐", "token/s"),
    ):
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
