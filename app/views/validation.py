"""Validation tab: bootstrap stability and agreement with a survey variable outside the indicators."""

from typing import List

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from common import Context
from ui import GROUND, INK_SOFT, RAIL, chart, html, split_grid
from zakat_mpi.validation import external_validation

STABLE_ARI = 0.7
EXTERNAL_NAMES = {"BLB": "Urban or rural (BLB)"}


def minutes(value: float) -> str:
    return "under a minute" if value < 1 else f"about {value:.0f} min"


def strength(cramers_v: float) -> str:
    if cramers_v < 0.1:
        return "negligible"
    if cramers_v < 0.3:
        return "weak"
    if cramers_v < 0.5:
        return "moderate"
    return "strong"


def external_candidates(ctx: Context) -> List[str]:
    """Survey variables that are not indicators and have a few categories."""
    skip = set(ctx.all_cols) | {"R"}
    return [c for c in ctx.df.columns if c not in skip and 2 <= ctx.df[c].nunique() <= 10]


def render_stability(ctx: Context) -> None:
    st.subheader("Stability")
    result = ctx.stability()
    if result is None:
        st.caption("Refits the model on subsamples of 80% of households and compares each new partition with the "
                   f"current one using the adjusted Rand index (ARI). A mean ARI above {STABLE_ARI} counts as stable.")
        left, _ = st.columns([2, 3])
        left.slider("Resamples", 10, 100, step=10, key="n_bootstrap")
        if st.button(f"Run stability check ({minutes(ctx.bootstrap_minutes())})", type="primary",
                     key="run_stability_tab"):
            with st.spinner(f"Refitting on {ctx.n_bootstrap} resamples"):
                ctx.run_stability()
            st.rerun()
        return

    values = np.asarray(result["ari_values"])
    verdict = "stable" if result["mean_ari"] >= STABLE_ARI else "not stable"
    left, right = st.columns([3, 2], gap="large")
    with left:
        fig = go.Figure(go.Histogram(x=values, xbins=dict(start=-0.1, end=1.0, size=0.05),
                                     marker=dict(color=RAIL, line=dict(color=GROUND, width=1))))
        fig.add_vline(x=STABLE_ARI, line=dict(color=INK_SOFT, width=1, dash="dot"))
        fig.add_annotation(x=STABLE_ARI, y=1, yref="paper", text="stable above 0.7", showarrow=False,
                           xanchor="left", yanchor="bottom", font=dict(color=INK_SOFT, size=12))
        fig.update_layout(title="Agreement with the full-sample partition, per resample",
                          xaxis=dict(title="Adjusted Rand index", range=[-0.1, 1.0]), yaxis_title="Resamples",
                          bargap=0)
        chart(fig, height=320)
    with right:
        st.markdown(f"Mean ARI **{result['mean_ari']:.2f}** (standard deviation {result['std_ari']:.2f}, "
                    f"range {result['min_ari']:.2f} to {result['max_ari']:.2f}) over "
                    f"{result['n_successful_iterations']} resamples: **{verdict}**.")
        st.caption("Each resample draws 80% of households without replacement and refits the model with the "
                   "same settings and seed.")


def render_external(ctx: Context) -> None:
    st.subheader("Agreement with a survey variable")
    candidates = external_candidates(ctx)
    if not candidates:
        st.caption("The survey has no categorical variable outside the indicators to compare with.")
        return
    if len(candidates) > 1:
        column = st.selectbox("Variable", candidates, format_func=lambda c: EXTERNAL_NAMES.get(c, c),
                              key="external_var")
    else:
        column = candidates[0]

    values = ctx.df[column]
    mask = values.notna().values
    result = external_validation(ctx.fit.labels[mask], values[mask].astype(str).values, column)
    pct = result["crosstab_pct"] / 100
    counts = result["crosstab"]
    categories = list(pct.columns)
    rows = []
    for cls in pct.index:
        name = f"Class {cls + 1}: {ctx.archetypes[cls]}"
        rows.append((name, list(pct.loc[cls]), f"{int(counts.loc[cls].sum())} households"))
    overall = values[mask].astype(str).value_counts(normalize=True).reindex(categories).fillna(0)
    rows.append(("All households", list(overall), f"{int(mask.sum())} households"))

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.caption(f"{EXTERNAL_NAMES.get(column, column)} within each class, one figure per 10% of the class.")
        html(split_grid(rows, categories))
    with right:
        p = result["p_value"]
        p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        st.markdown(f"χ² = {result['chi_square']:.2f}, df = {result['degrees_of_freedom']}, {p_text}. "
                    f"Cramér's V = **{result['cramers_v']:.2f}** ({strength(result['cramers_v'])}); "
                    f"normalised mutual information = {result['nmi']:.3f}.")
        if column not in ctx.all_cols:
            st.caption(f"{column} is not one of the clustering indicators, so this is an independent check: "
                       "a significant χ² means the classes differ on it, and Cramér's V says by how much.")
        with st.expander("Counts"):
            table = counts.copy()
            table.index = [f"Class {i + 1}" for i in table.index]
            st.dataframe(table, width="stretch")


def render(ctx: Context) -> None:
    render_stability(ctx)
    render_external(ctx)
