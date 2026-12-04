"""Genetic search tab: evolve method, K and indicator subset towards a higher Zakat Effectiveness Score."""

import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import Context, binary_matrix
from ui import INK_SOFT, RAIL, chart
from zakat_mpi.clustering import METHODS
from zakat_mpi.indicators import MAQASID, label
from zakat_mpi.search import GeneticSearch, Weights

COMPONENTS = {"silhouette": "Silhouette", "stability": "Stability", "balance": "Balance",
              "maqasid": "Maqasid separation"}


def apply_result(method: str, k: int, cols: list) -> None:
    st.session_state["method"] = method
    st.session_state["k"] = k
    st.session_state["indicators"] = cols
    st.session_state["drop_redundant"] = False


def history_chart(history: list) -> go.Figure:
    frame = pd.DataFrame(history)
    fig = go.Figure()
    fig.add_scatter(x=frame["generation"], y=frame["best"], name="Best", mode="lines+markers",
                    line=dict(color=RAIL, width=2))
    fig.add_scatter(x=frame["generation"], y=frame["average"], name="Average", mode="lines+markers",
                    line=dict(color=INK_SOFT, width=1.5, dash="dot"))
    fig.update_layout(title="Score by generation", xaxis=dict(title="Generation", dtick=1),
                      yaxis=dict(title="Zakat Effectiveness Score", rangemode="tozero"))
    return fig


def candidates_table(evaluations: list, cols: list) -> pd.DataFrame:
    rows = []
    for e in evaluations:
        c = e.chromosome
        rows.append({"Method": METHODS[c.method], "K": c.k, "Indicators": c.n_features, "Score": e.zes,
                     **{name: e.components.get(key) for key, name in COMPONENTS.items()}})
    return pd.DataFrame(rows)


def score_columns() -> dict:
    return {name: st.column_config.NumberColumn(format="%.3f") for name in ["Score", *COMPONENTS.values()]}


def run_search(ctx: Context, settings: dict) -> dict:
    cols = ctx.all_cols
    X = binary_matrix(ctx.df, cols)
    weights = Weights(settings["w_silhouette"], settings["w_stability"], settings["w_balance"], settings["w_maqasid"])
    search = GeneticSearch(X, [cols.index(c) for c in MAQASID if c in cols], weights,
                           k_range=settings["k_range"], mutation_rate=settings["mutation"])
    progress = st.progress(0.0, text="Starting")
    plot = st.empty()
    total = settings["population"] * settings["generations"]
    start = time.time()
    history = []

    def report(gen: int, i: int, n: int) -> None:
        done = (gen - 1) * n + i
        progress.progress(done / total, text=f"Generation {gen} of {settings['generations']}, candidate {i} of {n}")

    last = None
    for generation in search.run(settings["population"], settings["generations"], settings["elite"], report):
        history.append({"generation": generation.number, "best": generation.best, "average": generation.average})
        with plot.container():
            chart(history_chart(history), height=300, key=f"search_live_{generation.number}")
        last = generation
    progress.empty()
    plot.empty()
    return {"settings": settings, "history": history, "best": last.best_overall, "top": last.top, "cols": cols,
            "seconds": time.time() - start}


def render_result(result: dict) -> None:
    best = result["best"]
    c = best.chromosome
    cols = result["cols"]
    used = [col for col, keep in zip(cols, c.mask) if keep]
    left_out = [col for col, keep in zip(cols, c.mask) if not keep]

    st.markdown(f"Best configuration: **{METHODS[c.method]}, K = {c.k}, {len(used)} of {len(cols)} indicators**, "
                f"score {best.zes:.3f}. Found in {result['seconds'] / 60:.1f} min over "
                f"{len(result['history'])} generations.")
    st.button("Use this configuration", type="primary", on_click=apply_result, args=(c.method, c.k, used),
              key="use_search_result")
    left, right = st.columns([3, 2], gap="large")
    with left:
        chart(history_chart(result["history"]), height=300, key="search_history")
    with right:
        parts = pd.DataFrame({"Component": list(COMPONENTS.values()),
                              "Value": [best.components.get(k) for k in COMPONENTS]})
        st.dataframe(parts, hide_index=True, width="stretch",
                     column_config={"Value": st.column_config.NumberColumn(format="%.3f")})
        st.caption("Indicators left out: " + (", ".join(label(col) for col in left_out) or "none") + ".")
    st.markdown("**Top five candidates in the last generation**")
    st.dataframe(candidates_table(result["top"], cols), hide_index=True, width="stretch",
                 column_config=score_columns())


def render(ctx: Context) -> None:
    st.subheader("Genetic search")
    st.caption("Searches over method (K-Modes or latent class analysis), K and the subset of indicators. Each "
               "candidate is scored by the Zakat Effectiveness Score: a weighted sum of the silhouette on Jaccard "
               "distances (rescaled to 0-1), stability over five quick bootstrap refits, class balance (smallest "
               "class over largest) and how far the Maqasid deprivation rate differs between classes. The search "
               "uses all indicators and the seed 42, so the same settings give the same result.")
    with st.form("search_form", border=False):
        a, b, c, d = st.columns(4)
        population = a.number_input("Candidates per generation", 6, 40, 10, step=2)
        generations = b.number_input("Generations", 2, 20, 5)
        elite = c.number_input("Best kept each generation", 1, 10, 3)
        mutation = d.number_input("Mutation rate", 0.05, 0.5, 0.15, step=0.05, format="%.2f")
        k_range = st.slider("Range of K", 2, 8, (2, 6))
        w = st.columns(4)
        w_silhouette = w[0].number_input("Weight: silhouette", 0.0, 1.0, 0.35, step=0.05, format="%.2f")
        w_stability = w[1].number_input("Weight: stability", 0.0, 1.0, 0.25, step=0.05, format="%.2f")
        w_balance = w[2].number_input("Weight: balance", 0.0, 1.0, 0.20, step=0.05, format="%.2f")
        w_maqasid = w[3].number_input("Weight: Maqasid separation", 0.0, 1.0, 0.20, step=0.05, format="%.2f")
        submitted = st.form_submit_button("Run search", type="primary")
        st.caption("Weights are rescaled to sum to 1. With the defaults a run takes about two minutes; "
                   "latent class candidates are the slow ones.")

    if submitted:
        settings = dict(population=int(population), generations=int(generations), elite=int(elite),
                        mutation=float(mutation), k_range=tuple(k_range), w_silhouette=w_silhouette,
                        w_stability=w_stability, w_balance=w_balance, w_maqasid=w_maqasid)
        st.session_state["search_result"] = run_search(ctx, settings)

    result = st.session_state.get("search_result")
    if result:
        render_result(result)
