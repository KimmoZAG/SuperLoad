"""Paper-width vector comparison exported from the verified condition summaries."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

NAMES = {"mooncake-agent": "Mooncake Tool & Agent", "mooncake-conversation": "Mooncake Conversation",
         "qwen-to-b": "Bailian To-B", "qwen-to-c": "Bailian To-C", "freeinference": "FreeInference"}
COLS = (("buffered", 0), ("buffered", 25), ("direct", 0), ("direct", 25))
PANELS = (("Smaller reloads", "P95 latency reduction (%)", "smaller_p95_reduction_pct", 1),
          ("Larger reloads", "P95 latency reduction (%)", "larger_p95_change_pct", -1),
          ("Both requests", "Throughput gain (%)", "throughput_change_pct", 1))


def main():
    root = Path(sys.argv[1])
    with (root / "conditions.csv").open() as src:
        records = {(r["cohort"], r["io"], int(r["gap_ms"])): r for r in csv.DictReader(src)}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.55))
    fig.subplots_adjust(left=0.206, right=0.995, top=0.95, bottom=0.16, wspace=0.13)
    ink = "#162a35"
    for i, (ax, (title, unit, metric, sign)) in enumerate(zip(axes, PANELS)):
        ax.set_xlim(0, 4)
        ax.set_ylim(5.05, -2.65)
        ax.axis("off")
        ax.text(2, -2.38, title, ha="center", va="center", color=ink, weight="bold", fontsize=10)
        ax.text(2, -1.80, unit, ha="center", va="center", color=ink)
        for middle, label in ((1, "Buffered"), (3, "Direct")):
            ax.text(middle, -1.08, label, ha="center", va="center", color=ink)
            ax.plot([middle-0.94, middle+0.94], [-0.81, -0.81], c="#788994", lw=0.65)
        for col, (_, gap) in enumerate(COLS):
            ax.text(col+0.5, -0.39, str(gap), ha="center", va="center", color=ink)
        for j, (key, name) in enumerate(NAMES.items()):
            if i == 0:
                ax.text(-0.11, j+0.5, name, ha="right", va="center", color=ink, fontsize=8.4)
            for k, (io, gap) in enumerate(COLS):
                value = sign * float(records[key, io, gap][metric])
                accent = to_rgb("#1f82a5" if value >= 0 else "#d78b52")
                t = 0.58 * min(1, abs(value) / 50)
                color = [1-t*(1-c) for c in accent]
                ax.add_patch(Rectangle((k, j), 1, 1, facecolor=color, edgecolor="#d0d8da", linewidth=0.42))
                line = f"{value:+.1f}".replace("-", "−") if abs(value) >= 0.05 else "0.0"
                ax.text(k+0.5, j+0.5, line, ha="center", va="center", color=ink, fontsize=8.3)
        ax.plot([2, 2], [0, 5], c="#89969b", lw=0.8)
    fig.text(0.02, 0.066, "Columns give the larger reload’s lead (ms). Positive values favor size-priority reads over round robin.",
             va="center", color=ink, fontsize=8.2)
    output = root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "read-priority.pdf")
    fig.savefig(output / "read-priority.png", dpi=185)
    plt.close(fig)

if __name__ == "__main__":
    main()
