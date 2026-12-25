"""Render the completed research overview chapters for Pages."""

from html import escape
from urllib.parse import urljoin

from markdown_it import MarkdownIt


GITHUB_OVERVIEW = "https://github.com/KimmoZAG/SuperLoad/blob/main/overview.md"
RAW_OVERVIEW = "https://raw.githubusercontent.com/KimmoZAG/SuperLoad/main/overview.md"
PAGES_FIGURES = "https://kimmozag.github.io/SuperLoad/figures/"
LIMITATIONS = "Why existing works fail?（现有方法的局限性）"


def render_overview(source, *, published_figures=None):
    published_figures = published_figures or {}
    markdown = MarkdownIt("js-default").enable("table")
    tokens = markdown.parse(source)
    headings = [
        index for index, token in enumerate(tokens)
        if token.type == "heading_open" and token.tag == "h2" and token.level == 0
    ]
    chapters = []
    for start, end in zip(headings, headings[1:] + [len(tokens)]):
        chapter = tokens[start:end]
        if len(chapter) == 3:
            continue

        for token in chapter:
            if token.type in ("heading_open", "heading_close"):
                token.tag = f"h{min(int(token.tag[1:]) + 1, 6)}"
            for inline in token.children or ():
                if inline.type == "link_open":
                    href = inline.attrGet("href")
                    inline.attrSet("href", "#references" if href == "docs/references.md" else urljoin(GITHUB_OVERVIEW, href))
                elif inline.type == "image":
                    source = inline.attrGet("src")
                    if source.startswith(PAGES_FIGURES):
                        inline.attrSet("src", f"figures/{source.removeprefix(PAGES_FIGURES)}")
                    elif source in published_figures:
                        inline.attrSet("src", published_figures[source])
                    else:
                        inline.attrSet("src", urljoin(RAW_OVERVIEW, source))
                    inline.attrSet("loading", "lazy")
                    inline.attrSet("decoding", "async")
        body = markdown.renderer.render(chapter, markdown.options, {})
        label = escape(chapter[1].content, quote=True)
        body = body.replace(
            "<table>", '<div class="table-scroll overview-table" tabindex="0" role="region" '
            f'aria-label="{label}"><table>',
        ).replace("</table>", "</table></div>")
        anchor = ' id="limitations"' if chapter[1].content == LIMITATIONS else ""
        chapters.append(f'<article class="overview-chapter"{anchor}>\n{body}</article>')
    return "\n".join(chapters)


def render_poster_results(summary):
    direct = summary["measurements"]["direct"]
    cases = direct["gaps"][25]
    fifo = cases["fifo"]
    superload = cases["superload"]
    longest = max(row["small_p95"]["median"] for row in (fifo, superload))
    small_rows = []
    for style, title, values in (("fifo", "原生 FIFO", fifo), ("superload", "SuperLoad", superload)):
        latency = values["small_p95"]["median"]
        small_rows.append(
            f'<li class="result-bar result-bar-{style}">'
            f'<span>{title}</span><strong>{latency / 1000:.2f} <small>s</small></strong>'
            f'<span class="result-track" aria-hidden="true">'
            f'<span style="--bar-width:{100 * latency / longest:.3f}%"></span></span></li>'
        )
    large_before = fifo["large_p95"]["median"] / 1000
    large_after = superload["large_p95"]["median"] / 1000
    throughput_before = fifo["gib_s"]["median"]
    throughput_after = superload["gib_s"]["median"]
    return (
        '<section class="poster-results" aria-labelledby="poster-results-title">'
        '<h2 id="poster-results-title">低回载量组 HBM 就绪 P95</h2>'
        '<p class="result-context">Direct I/O · 高回载量请求早到 25 ms · '
        f'{direct["pairs"]} 对 × {direct["repeat"]} 轮</p>'
        f'<ul class="result-bars">{"".join(small_rows)}</ul>'
        '<dl class="poster-tradeoffs">'
        f'<div><dt>高回载量组 HBM 就绪 P95</dt><dd>{large_before:.2f} → {large_after:.2f} <small>s</small></dd></div>'
        f'<div><dt>双请求吞吐</dt><dd>{throughput_before:.3f} → {throughput_after:.3f} '
        '<small>GiB/s</small></dd></div></dl></section>'
    )
