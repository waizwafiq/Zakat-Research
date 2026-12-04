"""Visual layer of the app: colours, chart template, page CSS and Isotype figure rows.

Shares of households are drawn as rows of ten house figures (one figure = 10%),
after the Isotype method of pictorial statistics.
"""

from html import escape
from typing import List, Optional, Sequence
from urllib.parse import quote

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

INK = "#1E1E1C"
INK_SOFT = "#55534C"
INK_LABEL = "#3A3933"  # row labels in the figure grids
INK_MUTED = "#7A766C"  # domain headers in the figure grids
GROUND = "#FAFAF7"
RAIL = "#23384F"
RAIL_TEXT = "#B9C6D3"  # secondary text on the sidebar; text selection
RULE = "#DDD9CF"
FIGURE_LINE = "#C9C6BD"  # outline of an empty figure

# One colour per class, in class order (class 1 is the largest).
CLASS_COLORS = ["#2F6F9F", "#C8402E", "#D9A23A", "#4C7A4F", "#6B5B95", "#8A5A44", "#3E8E8E", "#B5577B"]
# Categories of a survey variable (e.g. urban / rural); kept apart from the class colours.
SPLIT_COLORS = ["#23384F", "#B3A88F", "#6F8496", "#5E544A", "#D2C8B4"]
# The one ramp for every probability or share on the page (0 to 1).
PROB_SCALE = [[0.0, "#F3F1EA"], [0.2, "#D6DEE5"], [0.45, "#9FB3C6"], [0.7, "#5F7F9E"], [0.85, "#2F4F6E"], [1.0, "#1A2C3F"]]
# Correlations (-1 to 1): warm grey for negative, the probability blue for positive; no class colours.
DIVERGING = [[0.0, "#5E544A"], [0.25, "#B3A88F"], [0.5, "#F3F1EA"], [0.75, "#9FB3C6"], [1.0, "#2F4F6E"]]

_HOUSE = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 12 12'>"
          "<path d='M6 .5 11.5 5.3V11.5H.5V5.3Z'/></svg>")
_HOUSE_URL = "url(\"data:image/svg+xml," + quote(_HOUSE) + "\")"
_OUTLINE = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 12 12'>"
            f"<path d='M6 1.15 11 5.53V11H1V5.53Z' fill='none' stroke='{FIGURE_LINE}' stroke-width='1' "
            "stroke-linejoin='round'/></svg>")
_OUTLINE_URL = "url(\"data:image/svg+xml," + quote(_OUTLINE) + "\")"

pio.templates["isotype"] = go.layout.Template(layout=dict(
    font=dict(family="Jost, system-ui, sans-serif", size=13, color=INK),
    paper_bgcolor=GROUND, plot_bgcolor=GROUND,
    colorway=CLASS_COLORS,
    xaxis=dict(showgrid=False, showline=True, zerolinecolor=RULE, linecolor=RULE, ticks="outside",
               tickcolor=RULE, automargin=True),
    yaxis=dict(showgrid=False, zerolinecolor=RULE, ticks="outside", tickcolor=RULE, automargin=True),
    margin=dict(l=8, r=8, t=72, b=8),
    title=dict(font=dict(size=15, color=INK), x=0, xanchor="left"),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, x=1, xanchor="right", title_text=""),
    hoverlabel=dict(font=dict(family="Jost, system-ui, sans-serif")),
))
pio.templates.default = "isotype"

CSS = f"""
<style>
.stApp {{ font-variant-numeric: tabular-nums; }}
::selection {{ background: {RAIL_TEXT}AA; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1360px; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ color: {RAIL_TEXT}; }}
[data-testid="stSidebar"] h1 {{ font-size: 1.45rem; padding-bottom: 0; }}
[data-testid="stSidebarHeader"] {{ height: 2.25rem; padding-top: 0.75rem; padding-bottom: 0; }}
[data-testid="stSidebarUserContent"] {{ padding-top: 0.25rem; }}
h1 {{ letter-spacing: -0.01em; }}
[data-baseweb="tab"][aria-selected="true"] p {{ font-weight: 600; color: {INK}; }}
[data-baseweb="tab-highlight"] {{ background-color: {INK}; }}
.zfacts {{ color: {INK_SOFT}; font-size: 0.95rem; margin-top: -0.4rem; }}
.zfacts b {{ color: {INK}; font-weight: 600; }}
.zf {{ position: relative; display: inline-block; width: var(--fs, 13px); height: var(--fs, 13px);
      margin-right: 3px; background: {_OUTLINE_URL} center / contain no-repeat; }}
.zf::after {{ content: ""; position: absolute; inset: 0;
      background: linear-gradient(90deg, var(--c) var(--p), transparent var(--p));
      -webkit-mask: {_HOUSE_URL} center / contain no-repeat; mask: {_HOUSE_URL} center / contain no-repeat; }}
.zfigs {{ display: inline-flex; align-items: center; white-space: nowrap; }}
.zgrid-wrap {{ overflow-x: auto; }}
.zgrid {{ display: grid; column-gap: 28px; align-items: center; font-size: 0.875rem; color: {INK}; }}
.zgrid .zkey {{ color: {INK_SOFT}; font-size: 0.8rem; align-self: end; padding-bottom: 6px; }}
.zgrid .zcls {{ align-self: start; padding-bottom: 6px; }}
.zgrid .zcname {{ font-size: 1.02rem; font-weight: 600; display: flex; gap: 8px; align-items: flex-start; }}
.zgrid .zcname .zsw {{ margin-top: calc((1lh - 14px) / 2); }}  /* centred on the first line of a wrapped name */
.zgrid .zcsub {{ color: {INK_SOFT}; font-size: 0.82rem; margin-left: 22px; }}
.zsw {{ width: 14px; height: 14px; border-radius: 2px; flex: none; }}
.zgrid .zdom {{ grid-column: 1 / -1; color: {INK_MUTED}; font-size: 0.78rem; font-weight: 600;
              padding: 12px 0 3px; border-top: 1px solid {RULE}; margin-top: 4px; }}
.zgrid .zlab {{ padding: 2px 0; color: {INK_LABEL}; }}
.zgrid .zlab.hot {{ font-weight: 600; color: {INK}; }}
.zgrid .zcell {{ display: flex; align-items: center; gap: 8px; padding: 2px 0; }}
.zgrid .zv {{ width: 34px; color: {INK_SOFT}; font-size: 0.82rem; }}
.zgrid .zrr {{ font-size: 0.8rem; font-weight: 600; }}
.zgrid .znone {{ grid-column: span var(--span, 1); color: {INK_SOFT}; font-size: 0.82rem; font-style: italic;
               padding: 2px 0; }}
.znote {{ color: {INK_SOFT}; font-size: 0.82rem; margin: 10px 0 0; }}
.zsplit {{ display: grid; grid-template-columns: minmax(200px, 260px) auto 1fr; column-gap: 18px; row-gap: 6px;
          align-items: center; font-size: 0.875rem; }}
.zlegend {{ display: flex; flex-wrap: wrap; gap: 18px; color: {INK_SOFT}; font-size: 0.82rem; margin-bottom: 8px; }}
.zlegend span {{ display: inline-flex; gap: 6px; align-items: center; }}
.zneeds {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 28px 36px;
          font-size: 0.875rem; color: {INK}; }}
.zneed {{ border-top: 3px solid var(--c); padding-top: 10px; }}
.zneed .zcname {{ font-size: 1rem; font-weight: 600; margin-bottom: 6px; }}
.zneed dl {{ margin: 0; }}
.zneed dt {{ color: {INK_SOFT}; font-size: 0.8rem; margin-top: 10px; }}
.zneed dd {{ margin: 2px 0 0; line-height: 1.45; }}
.zneed .zrr {{ color: var(--c); }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def chart(fig: go.Figure, height: Optional[int] = None, key: Optional[str] = None) -> None:
    """Render a Plotly figure with the app's template (not Streamlit's chart theme)."""
    # Streamlit's frontend replaces template backgrounds, so set them on the figure itself.
    fig.update_layout(paper_bgcolor=GROUND, plot_bgcolor=GROUND)
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False}, key=key)


def class_color(i: int) -> str:
    return CLASS_COLORS[i % len(CLASS_COLORS)]


def figure_row(share: float, color: str, n: int = 10, size: int = 13) -> str:
    """Ten house figures filled left to right by `share` (0-1); a part figure shows the remainder."""
    cells = []
    for i in range(n):
        part = min(max(share * n - i, 0.0), 1.0) * 100
        cells.append(f'<i class="zf" style="--c:{color};--p:{part:.0f}%;--fs:{size}px"></i>')
    return '<span class="zfigs">' + "".join(cells) + "</span>"


def split_row(shares: Sequence[float], colors: Sequence[str], n: int = 10, size: int = 13) -> str:
    """Ten figures coloured by consecutive category shares (an Isotype part-to-whole row)."""
    bounds, total = [], 0.0
    for s in shares:
        total += s
        bounds.append(total * n)
    cells = []
    for i in range(n):
        # colour of figure i: the category whose cumulative bound first exceeds its midpoint
        mid = i + 0.5
        idx = next((j for j, b in enumerate(bounds) if mid < b), len(bounds) - 1)
        cells.append(f'<i class="zf" style="--c:{colors[idx % len(colors)]};--p:100%;--fs:{size}px"></i>')
    return '<span class="zfigs">' + "".join(cells) + "</span>"


def key_figure(text: str = "= 10% of the class") -> str:
    return f'{figure_row(1.0, INK, n=1, size=12)} {escape(text)}'


def profile_grid(classes: List[dict], groups: List[tuple]) -> str:
    """Isotype profile: one row per indicator, one column of figures per class.

    classes: [{"name", "subtitle" (list of str), "color"}]
    groups: [(domain, [(label, [share per class], [rr per class], [marked per class])])]
    A row whose shares are None shows its label and a note instead: (label, None, None, note).
    """
    k = len(classes)
    figure_size = 13 if k <= 4 else 11 if k <= 6 else 9
    columns = f"minmax(200px, 250px) repeat({k}, minmax({10 * (figure_size + 3) + 90}px, 1fr))"
    out = [f'<div class="zgrid-wrap"><div class="zgrid" style="grid-template-columns:{columns}">',
           f'<div class="zkey">{key_figure()}</div>']
    for c in classes:
        subs = "".join(f'<div class="zcsub">{escape(s)}</div>' for s in c["subtitle"])
        out.append(f'<div class="zcls"><div class="zcname"><span class="zsw" style="background:{c["color"]}"></span>'
                   f'{escape(c["name"])}</div>{subs}</div>')
    for domain, rows in groups:
        out.append(f'<div class="zdom">{escape(domain)}</div>')
        for label, shares, rrs, marks in rows:
            if shares is None:
                out.append(f'<div class="zlab">{escape(label)}</div>'
                           f'<div class="znone" style="--span:{k}">{escape(marks)}</div>')
                continue
            out.append(f'<div class="zlab{" hot" if any(marks) else ""}">{escape(label)}</div>')
            for i, (share, rr, marked) in enumerate(zip(shares, rrs, marks)):
                mark = f'<span class="zrr" style="color:{classes[i]["color"]}">×{rr:.1f}</span>' if marked else ""
                out.append(f'<div class="zcell">{figure_row(share, classes[i]["color"], size=figure_size)}'
                           f'<span class="zv">{share:.2f}</span>{mark}</div>')
    out.append("</div></div>")
    return "".join(out)


def rate_grid(groups: List[tuple]) -> str:
    """Isotype rows for single shares: [(domain, [(label, share)])]."""
    out = ['<div class="zgrid-wrap"><div class="zgrid" style="grid-template-columns:minmax(200px,250px) auto 1fr">',
           f'<div class="zkey">{key_figure("= 10% of households")}</div><div></div><div></div>']
    for domain, rows in groups:
        out.append(f'<div class="zdom">{escape(domain)}</div>')
        for label, share in rows:
            if share == 0:
                out.append(f'<div class="zlab">{escape(label)}</div>'
                           '<div class="znone" style="--span:2">No household is deprived on this indicator</div>')
                continue
            out.append(f'<div class="zlab">{escape(label)}</div><div class="zcell">{figure_row(share, RAIL)}</div>'
                       f'<div class="zv">{share:.2f}</div>')
    out.append("</div></div>")
    return "".join(out)


def split_grid(rows: List[tuple], categories: Sequence[str], colors: Sequence[str] = SPLIT_COLORS) -> str:
    """Rows of part-to-whole figures: [(label, [share per category], note)]."""
    legend = "".join(f'<span>{figure_row(1.0, colors[i % len(colors)], n=1, size=12)}{escape(str(c))}</span>'
                     for i, c in enumerate(categories))
    out = [f'<div class="zlegend">{legend}</div><div class="zsplit">']
    for label, shares, note in rows:
        out.append(f'<div class="zlab">{escape(label)}</div><div>{split_row(shares, colors)}</div>'
                   f'<div class="zv" style="width:auto">{escape(note)}</div>')
    out.append("</div>")
    return "".join(out)


def needs_grid(classes: List[dict]) -> str:
    """Per class: indicators deprived well above the sample rate, below it, and suggested assistance.

    classes: [{"name", "color", "high": [(label, rr)], "low": [label], "aid": [str]}]
    """
    out = ['<div class="zneeds">']
    for c in classes:
        high = "<br>".join(f'{escape(lab)} <span class="zrr">×{rr:.1f}</span>' for lab, rr in c["high"]) or "None"
        low = ", ".join(escape(lab) for lab in c["low"]) or "None"
        aid = "<br>".join(escape(a) for a in c["aid"])
        out.append(f'<div class="zneed" style="--c:{c["color"]}"><div class="zcname">{escape(c["name"])}</div><dl>'
                   f'<dt>Deprived at 1.5 times the sample rate or more (at least 5 households)</dt><dd>{high}</dd>'
                   f'<dt>Deprived at under two thirds of the sample rate</dt><dd>{low}</dd>'
                   f'<dt>Suggested zakat assistance</dt><dd>{aid}</dd></dl></div>')
    out.append("</div>")
    return "".join(out)


def html(markup: str) -> None:
    st.html(markup)
