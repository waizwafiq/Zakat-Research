"""Data and indicators tab: deprivation rates, indicator correlation, MCA map, distances and the survey table."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (REDUNDANCY_THRESHOLD, Context, binary_matrix, cached_mca, cached_tetrachoric,
                    discard_edits, edited_cells, editor_key)
from ui import DIVERGING, GROUND, INK, PROB_SCALE, RAIL, chart, class_color, html, rate_grid
from zakat_mpi.clustering import distance_matrix
from zakat_mpi.dataset import get_variable_metadata
from zakat_mpi.features import identify_redundant_features
from zakat_mpi.indicators import INDICATOR_GROUPS, label

METRICS = {"hamming": "Hamming", "jaccard": "Jaccard", "dice": "Dice"}
LABEL_DISTANCE = 0.6  # MCA map: only indicators this far from the centre get a printed name


def render_rates(ctx: Context) -> None:
    X = binary_matrix(ctx.df, ctx.all_cols)
    rate = dict(zip(ctx.all_cols, X.mean(axis=0)))
    groups = [(domain, [(lab, rate[col]) for col, lab in items if col in rate])
              for domain, items in INDICATOR_GROUPS.items()]
    st.subheader("How common each deprivation is")
    st.caption(f"Share of all {len(ctx.df)} households deprived on each of the {len(ctx.all_cols)} indicators. "
               "An indicator no household is deprived on cannot separate the classes.")
    html(rate_grid(groups))


def render_correlation(ctx: Context) -> None:
    st.subheader("Correlation between indicators")
    frame = pd.DataFrame(binary_matrix(ctx.df, ctx.selected), columns=ctx.selected)
    varying = [c for c in ctx.selected if frame[c].nunique() > 1]
    corr = cached_tetrachoric(frame[varying])
    names = [label(c) for c in varying]
    left, right = st.columns([3, 2], gap="large")
    with left:
        fig = go.Figure(go.Heatmap(z=corr.values, x=names, y=names, zmin=-1, zmax=1, colorscale=DIVERGING,
                                   colorbar=dict(thickness=10, outlinewidth=0, title="ρ"),
                                   hovertemplate="%{y}<br>%{x}<br>ρ = %{z:.2f}<extra></extra>"))
        fig.update_layout(title="Tetrachoric correlation", yaxis=dict(autorange="reversed"),
                          xaxis=dict(tickangle=-45, tickfont=dict(size=11)), yaxis_tickfont=dict(size=11))
        chart(fig, height=620)
    with right:
        constant = [label(c) for c in ctx.selected if c not in varying]
        if constant:
            st.caption("Left out because every household has the same value: " + ", ".join(constant) + ".")
        pairs = identify_redundant_features(corr, threshold=REDUNDANCY_THRESHOLD)
        if not pairs:
            values = corr.where(~np.eye(len(corr), dtype=bool)).abs().stack()
            a, b = values.idxmax()
            st.markdown(f"No pair of indicators has |ρ| above {REDUNDANCY_THRESHOLD}, so none is redundant. "
                        f"The strongest pair is {label(a)} and {label(b)} (ρ = {corr.loc[a, b]:.2f}).")
            st.caption("Tetrachoric correlation estimates the correlation between the continuous tendencies behind "
                       "two yes/no indicators. Rare indicators give wide estimates, so read single values with care.")
            return
        st.markdown(f"**{len(pairs)} pairs** have |ρ| above {REDUNDANCY_THRESHOLD}, so each pair carries nearly "
                    "the same information.")
        table = pd.DataFrame([{"Indicator": label(a), "Paired with": label(b), "ρ": r,
                               "Dropped": label(a) if a in ctx.dropped else label(b) if b in ctx.dropped else ""}
                              for a, b, r in pairs])
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"ρ": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Turn on “Drop one of each redundant pair” in the sidebar to drop the indicator with the lower "
                   "variance from each pair.")


def render_mca(ctx: Context) -> None:
    st.subheader("Households on the first two MCA dimensions")
    frame = pd.DataFrame(ctx.X, columns=ctx.cols)
    mca = cached_mca(frame, 5)
    coords = mca["coordinates"]
    inertia = mca["explained_inertia"]
    fig = go.Figure()
    for i, name in enumerate(ctx.class_names):
        pts = coords[ctx.fit.labels == i]
        fig.add_scatter(x=pts["Dim1"], y=pts["Dim2"], mode="markers", name=f"{name}: {ctx.archetypes[i]}",
                        marker=dict(color=class_color(i), size=6, opacity=0.65, line=dict(width=0)),
                        hovertemplate=f"{name}<extra></extra>")
    categories = mca["column_coordinates"]
    deprived = categories[[name.endswith("_1") for name in categories.index]]
    names = [label(name[:-2]) for name in deprived.index]
    x, y = deprived["Dim1"].values, deprived["Dim2"].values
    far = np.hypot(x, y) > LABEL_DISTANCE
    # a printed name goes below its diamond when another printed name sits just above it
    below = [any(far[j] and j != i and abs(x[j] - x[i]) < 0.6 and 0 < y[j] - y[i] < 0.3 for j in range(len(x)))
             for i in range(len(x))]
    fig.add_scatter(x=x, y=y, mode="markers+text", name="Deprived on (hover for name)",
                    text=[n if f else "" for n, f in zip(names, far)], customdata=names,
                    textposition=["bottom center" if b else "top center" for b in below],
                    textfont=dict(size=11, color=INK), marker=dict(symbol="diamond", size=8, color=INK),
                    hovertemplate="%{customdata}<extra></extra>")
    fig.update_layout(xaxis=dict(title=f"Dimension 1 ({inertia[0]:.0%} of inertia)", zeroline=True),
                      yaxis=dict(title=f"Dimension 2 ({inertia[1]:.0%} of inertia)", zeroline=True))
    chart(fig, height=560)
    st.caption("Multiple correspondence analysis places households with similar deprivation patterns close "
               "together. Each diamond marks the households deprived on that indicator; the further it sits from "
               "the centre, the rarer and more distinctive that deprivation is. Hierarchical clustering on MCA "
               "uses the first five dimensions.")


def render_distances(ctx: Context) -> None:
    with st.expander("How the distance metrics compare: Jaccard, Hamming and Dice"):
        st.markdown(
            "In this survey 1 means deprived and 0 means not deprived, so the two values are not symmetric. "
            "Hamming distance counts every mismatch and treats two households that both lack a deprivation "
            "(a 0-0 match) as alike. Because most households are not deprived on most indicators, these 0-0 "
            "matches dominate and well-off households end up grouped together. Jaccard distance ignores 0-0 "
            "matches and asks only how much the deprivations two households have overlap; Dice is the same "
            "but counts shared deprivations twice. The clustering uses Jaccard.")
        a, b, c = st.columns(3)
        a.latex(r"d_H = \frac{1}{P}\sum_{j=1}^{P} |x_{ij} - x_{kj}|")
        b.latex(r"d_J = 1 - \frac{M_{11}}{M_{01} + M_{10} + M_{11}}")
        c.latex(r"d_D = 1 - \frac{2M_{11}}{2M_{11} + M_{01} + M_{10}}")
        st.caption("M₁₁ counts indicators on which both households are deprived; M₀₁ and M₁₀ count those on which "
                   "only one is.")

        n = st.slider("Households in the sample", 50, 200, 100, step=25, key="distance_sample")
        idx = np.random.RandomState(42).choice(len(ctx.X), min(n, len(ctx.X)), replace=False)
        idx = idx[np.argsort(ctx.fit.labels[idx], kind="stable")]
        sample = ctx.X[idx]
        matrices = {m: distance_matrix(sample, m) for m in METRICS}
        upper = np.triu_indices(len(idx), k=1)
        bins = np.linspace(0, 1, 41)
        y_max = max(np.histogram(m[upper], bins=bins)[0].max() for m in matrices.values()) * 1.05
        columns = st.columns(3)
        for col, (metric, matrix) in zip(columns, matrices.items()):
            fig = go.Figure(go.Heatmap(z=matrix, zmin=0, zmax=1, colorscale=PROB_SCALE, showscale=metric == "dice",
                                       colorbar=dict(thickness=10, outlinewidth=0),
                                       hovertemplate="distance %{z:.2f}<extra></extra>"))
            fig.update_layout(title=METRICS[metric],
                              xaxis=dict(showticklabels=False, showline=False, zeroline=False, ticks=""),
                              yaxis=dict(showticklabels=False, zeroline=False, ticks="", autorange="reversed",
                                         scaleanchor="x"))
            hist = go.Figure(go.Histogram(x=matrix[upper], xbins=dict(start=0, end=1, size=0.025),
                                          marker=dict(color=RAIL, line=dict(color=GROUND, width=1))))
            hist.update_layout(xaxis=dict(title="Distance", range=[0, 1]),
                               yaxis=dict(title="Pairs" if metric == "hamming" else None, range=[0, y_max]),
                               margin=dict(t=8), bargap=0)
            with col:
                chart(fig, height=300, key=f"distance_{metric}")
                chart(hist, height=200, key=f"distance_hist_{metric}")
        st.caption("Households are sorted by class, so blocks along the diagonal show how well each metric "
                   "separates the classes. Below each matrix: how its pairwise distances spread, on the same "
                   "scales. Hamming bunches pairs at small distances because shared absences count as matches.")
        stats = pd.DataFrame([{"Metric": METRICS[m], "Mean": v[upper].mean(), "Median": np.median(v[upper]),
                               "Std": v[upper].std(), "Min": v[upper].min(), "Max": v[upper].max()}
                              for m, v in matrices.items()])
        st.dataframe(stats, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f")
                                    for c in ["Mean", "Median", "Std", "Min", "Max"]})


def render_table(ctx: Context) -> None:
    edits = edited_cells()
    n_edits = sum(len(v) for v in edits.values())
    title = "Survey data" + (f": {n_edits} edited cells in use" if n_edits else "")
    with st.expander(title):
        data_tab, variables_tab = st.tabs(["Data", "Variables"])
        with data_tab:
            st.caption("Edit a cell to see how the result changes; every tab uses the edited values. "
                       "The file on disk is not changed.")
            names = {col: st.column_config.Column(label(col), help=col) for col in ctx.all_cols}
            st.data_editor(ctx.original, key=editor_key(), width="stretch", height=420, disabled=["R"],
                           column_config={"R": st.column_config.Column("Household (R)"), **names})
            left, right, _ = st.columns([1, 1, 3])
            left.download_button("Download data (CSV)", ctx.df.to_csv(index=False).encode("utf-8"),
                                 "mpi_survey.csv", "text/csv")
            if n_edits:
                right.button("Discard edits", on_click=discard_edits)
        with variables_tab:
            st.dataframe(get_variable_metadata(ctx.df, ctx.meta), hide_index=True, width="stretch")


def render(ctx: Context) -> None:
    render_rates(ctx)
    render_correlation(ctx)
    render_mca(ctx)
    render_distances(ctx)
    render_table(ctx)
