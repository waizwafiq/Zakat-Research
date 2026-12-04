"""Choose K and compare tab: fit statistics across K, and the four methods side by side."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import K_VALUES, Context, compare, fingerprint, has_run, mark_run, scan
from zakat_mpi.clustering import METHODS
from ui import CLASS_COLORS, INK_SOFT, PROB_SCALE, RAIL, RULE, chart, html, split_grid


SHORT_NAMES = {"Latent class analysis": "LCA", "K-Modes": "K-Modes", "Hierarchical (Jaccard)": "HAC Jaccard",
               "Hierarchical on MCA": "HAC MCA"}


def scan_key(ctx: Context) -> str:
    return fingerprint("scan", ctx.X, ctx.method, ctx.options_key)


def compare_key(ctx: Context) -> str:
    return fingerprint("compare", ctx.X, ctx.k, ctx.all_options_key)


def best_k(scan: pd.DataFrame, method: str) -> int:
    if method == "lca":
        return int(scan.loc[scan["bic"].idxmin(), "K"])
    return int(scan.loc[scan["silhouette_jaccard"].idxmax(), "K"])


def use_k(k: int) -> None:
    st.session_state["k"] = k


def scan_chart(scan: pd.DataFrame, method: str, current: int, best: int) -> go.Figure:
    fig = go.Figure()
    if method == "lca":
        last = scan.iloc[-1]
        fig.add_scatter(x=scan["K"], y=scan["bic"], name="BIC", mode="lines+markers", line=dict(color=RAIL, width=2))
        fig.add_scatter(x=scan["K"], y=scan["aic"], name="AIC", mode="lines+markers",
                        line=dict(color=INK_SOFT, width=1.5, dash="dot"))
        for name, column, color in [("BIC", "bic", RAIL), ("AIC", "aic", INK_SOFT)]:
            fig.add_annotation(x=last["K"], y=last[column], text=name, showarrow=False, xanchor="left", xshift=8,
                               font=dict(color=color, size=12))
        title = "Information criteria by K (lower is better)"
    else:
        fig.add_scatter(x=scan["K"], y=scan["silhouette_jaccard"], name="Silhouette (Jaccard)",
                        mode="lines+markers", line=dict(color=RAIL, width=2))
        title = "Silhouette on Jaccard distances by K (higher is better)"
    fig.add_vline(x=current, line=dict(color=RULE, width=8), layer="below")
    fig.add_annotation(x=current, y=1, yref="paper", text=f"current K = {current}", showarrow=False,
                       yanchor="bottom", font=dict(color=INK_SOFT, size=12))
    fig.update_layout(title=title, xaxis=dict(title="Number of classes (K)", dtick=1), yaxis=dict(title=None,
                      tickformat=",.0f"), showlegend=False)
    return fig


def render_scan(ctx: Context) -> None:
    st.subheader("Number of classes")
    measure = "BIC and AIC" if ctx.method == "lca" else "the silhouette on Jaccard distances"
    duration = "4 to 10 minutes" if ctx.method == "lca" else "under a minute"
    key = scan_key(ctx)
    if not has_run(key):
        st.caption(f"Fits the current method at K = {K_VALUES[0]} to {K_VALUES[-1]} and compares {measure}. "
                   f"Takes {duration} the first time. Each fit is saved as it finishes, so later runs and "
                   "the current K come from the cache.")
        if st.button(f"Fit K = {K_VALUES[0]} to {K_VALUES[-1]}", type="primary", key="run_scan"):
            bar = st.progress(0.0, text="Starting")
            scan(ctx.X, ctx.method, ctx.options, lambda i, k: bar.progress(
                i / len(K_VALUES), text=f"Fitting K = {k} ({i + 1} of {len(K_VALUES)})"))
            mark_run(key)
            st.rerun()
        return

    table_k = scan(ctx.X, ctx.method, ctx.options)
    best = best_k(table_k, ctx.method)
    left, right = st.columns([3, 2], gap="large")
    with left:
        chart(scan_chart(table_k, ctx.method, ctx.k, best), height=340)
    with right:
        criterion = "lowest BIC" if ctx.method == "lca" else "highest silhouette"
        st.markdown(f"The {criterion} is at **K = {best}**.")
        tiny = table_k[table_k["smallest_share"] < 0.05]["K"].tolist()
        if tiny:
            st.caption("At K = " + ", ".join(str(k) for k in tiny) + " the smallest class holds under 5% of "
                       "households, which makes it hard to interpret.")
        if best != ctx.k:
            st.button(f"Use K = {best}", on_click=use_k, args=(best,), key="use_best_k")
        columns = ["K", "smallest_share", "silhouette_jaccard"]
        names = {"smallest_share": "Smallest class", "silhouette_jaccard": "Silhouette", "bic": "BIC",
                 "aic": "AIC", "entropy": "Entropy"}
        if ctx.method == "lca":
            columns = ["K", "bic", "aic", "entropy", "smallest_share"]
        table = table_k[columns].rename(columns=names)
        table["Smallest class"] = table["Smallest class"] * 100
        for column in ("BIC", "AIC"):
            if column in table:
                table[column] = table[column].round().astype(int)
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "Smallest class": st.column_config.NumberColumn(format="%.1f%%"),
            "BIC": st.column_config.NumberColumn(format="localized"),
            "AIC": st.column_config.NumberColumn(format="localized"),
            "Entropy": st.column_config.NumberColumn(format="%.2f"),
            "Silhouette": st.column_config.NumberColumn(format="%.3f")})


def render_compare(ctx: Context) -> None:
    st.subheader(f"The four methods at K = {ctx.k}")
    key = compare_key(ctx)
    if not has_run(key):
        st.caption("Fits all four methods at the current K and measures how far their partitions agree. "
                   "Latent class analysis is the slow one; fits already made come from the cache.")
        if st.button(f"Compare methods at K = {ctx.k}", type="primary", key="run_compare"):
            bar = st.progress(0.0, text="Starting")
            compare(ctx.X, ctx.k, ctx.options, lambda i, m: bar.progress(
                i / len(METHODS), text=f"Fitting {METHODS[m]} ({i + 1} of {len(METHODS)})"))
            mark_run(key)
            st.rerun()
        return

    table, ari = compare(ctx.X, ctx.k, ctx.options)
    n = len(ctx.fit.labels)
    rows = []
    for _, row in table.iterrows():
        sizes = [int(s) for s in row["Class sizes"].split(" / ")]
        rows.append((row["Method"], [s / n for s in sizes], row["Class sizes"]))
    html(split_grid(rows, [f"Class {i + 1}" for i in range(ctx.k)], CLASS_COLORS))
    html('<p class="znote">Class sizes by method, one figure per 10% of households. A method that puts nearly '
         'every household in one class has not found a useful split at this K.</p>')

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.dataframe(table.drop(columns=["Class sizes"]), hide_index=True, width="stretch", column_config={
            "Silhouette (Jaccard)": st.column_config.NumberColumn(format="%.3f"),
            "Davies-Bouldin": st.column_config.NumberColumn(format="%.2f"),
            "Calinski-Harabasz": st.column_config.NumberColumn(format="%.1f")})
        st.caption("Silhouette: higher is better. Davies-Bouldin: lower is better. "
                   "Calinski-Harabasz: higher is better.")
        st.download_button("Download comparison (CSV)", table.to_csv(index=False).encode("utf-8"),
                           f"method_comparison_k{ctx.k}.csv", "text/csv")
    with right:
        fig = go.Figure(go.Heatmap(z=ari.values, x=[SHORT_NAMES.get(c, c) for c in ari.columns], y=ari.index,
                                   zmin=0, zmax=1,
                                   colorscale=PROB_SCALE, text=np.round(ari.values, 2), texttemplate="%{text}",
                                   colorbar=dict(thickness=10, outlinewidth=0)))
        fig.update_layout(title="Agreement between methods (adjusted Rand index)",
                          yaxis=dict(autorange="reversed", showline=False, ticks=""),
                          xaxis=dict(showline=False, ticks=""))
        chart(fig, height=340)
        st.caption("1 means two methods give the same partition; 0 means agreement no better than chance.")


def render(ctx: Context) -> None:
    render_scan(ctx)
    render_compare(ctx)
