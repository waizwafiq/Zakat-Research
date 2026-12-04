"""ZE-Workbench: clustering of the MPI survey households into poverty profiles.

One page. The sidebar holds the settings (method, number of classes, indicators);
the main area shows the current clustering and, in tabs, the slower checks.

Run from the repository root: streamlit run app/ZE_Workbench.py
"""

import pandas as pd
import streamlit as st

st.set_page_config(page_title="ZE-Workbench", layout="wide", initial_sidebar_state="auto")

from common import (METHOD_OPTIONS, Context, build_context, has_run, load_survey, scan,  # noqa: E402
                    working_data)
from ui import CLASS_COLORS, html, inject_css, split_row  # noqa: E402
from views import data, model_choice, profiles, search, validation  # noqa: E402
from zakat_mpi.clustering import DEFAULT_OPTIONS, METHODS  # noqa: E402
from zakat_mpi.indicators import DOMAIN_OF, indicator_columns, label  # noqa: E402

inject_css()

original, meta = load_survey()
df = working_data(original)
all_cols = indicator_columns(df.columns)

defaults = {"method": "lca", "k": 2, "indicators": list(all_cols), "drop_redundant": False, "n_bootstrap": 30,
            **{f"opt_{name}": value for name, value in DEFAULT_OPTIONS.items()}}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)


def use_all_indicators() -> None:
    st.session_state["indicators"] = list(all_cols)


# ---------------------------------------------------------------- settings rail
with st.sidebar:
    st.title("ZE-Workbench")
    st.caption(f"MPI survey · {len(df)} households")

    method = st.radio("Method", list(METHODS), format_func=METHODS.get, key="method")
    k = st.slider("Number of classes (K)", 2, 8, key="k")
    k_hint = st.empty()  # filled in once the fit is known

    selected = st.session_state["indicators"]
    with st.expander(f"Indicators: {len(selected)} of {len(all_cols)}"):
        selected = st.multiselect("Indicators", all_cols, format_func=label, key="indicators",
                                  label_visibility="collapsed")
        drop_pairs = st.toggle("Drop one of each redundant pair (|ρ| > 0.9)", key="drop_redundant")
        if len(selected) < len(all_cols):
            st.button("Use all indicators", on_click=use_all_indicators, type="tertiary")

    if METHOD_OPTIONS[method]:
        with st.expander("Method options"):
            if method == "kmodes":
                st.selectbox("Initialisation", ["huang", "cao"], key="opt_kmodes_init",
                             format_func=str.capitalize)
            elif method == "hac_jaccard":
                st.selectbox("Linkage", ["average", "complete", "single"], key="opt_hac_linkage",
                             format_func=str.capitalize)
            elif method == "hac_mca":
                st.slider("MCA dimensions", 2, 10, key="opt_mca_components")
                st.selectbox("Linkage", ["ward", "average", "complete"], key="opt_mca_linkage",
                             format_func=str.capitalize)
    exports = st.container()

options = {name: st.session_state[f"opt_{name}"] for name in DEFAULT_OPTIONS}

if len(selected) < 3:
    st.title("Choose at least three indicators")
    st.caption("The clustering needs three or more indicators. Add them in the sidebar under Indicators.")
    st.stop()

with st.spinner(f"Fitting {METHODS[method]} with {k} classes"):
    ctx: Context = build_context(original, df, meta, all_cols, selected, drop_pairs, method, k, options)


# ---------------------------------------------------------------- exports and K hint (need the fit)
def assignments(ctx: Context) -> pd.DataFrame:
    out = ctx.df[[c for c in ["R", "BLB"] if c in ctx.df.columns] + ctx.cols].copy()
    out["class"] = ctx.fit.labels + 1
    out["archetype"] = [ctx.archetypes[c] for c in ctx.fit.labels]
    if ctx.fit.membership is not None:
        for i in range(ctx.fit.membership.shape[1]):
            out[f"p_class_{i + 1}"] = ctx.fit.membership[:, i].round(4)
    return out


def profile_table(ctx: Context) -> pd.DataFrame:
    rows = [{"indicator": label(col), "variable": col, "domain": DOMAIN_OF.get(col, ""), "class": i + 1,
             "share_deprived": round(float(ctx.irp.loc[name, col]), 4),
             "relative_risk": round(float(ctx.rr.loc[name, col]), 4)}
            for col in ctx.cols for i, name in enumerate(ctx.class_names)]
    return pd.DataFrame(rows)


stem = f"{ctx.method}_k{ctx.n_classes}"
with exports:
    st.download_button("Class assignments (CSV)", assignments(ctx).to_csv(index=False).encode("utf-8"),
                       f"assignments_{stem}.csv", "text/csv", type="tertiary", icon=":material/download:")
    st.download_button("Class profiles (CSV)", profile_table(ctx).to_csv(index=False).encode("utf-8"),
                       f"profiles_{stem}.csv", "text/csv", type="tertiary", icon=":material/download:")

if has_run(model_choice.scan_key(ctx)):
    best = model_choice.best_k(scan(ctx.X, ctx.method, ctx.options), ctx.method)
    criterion = "Lowest BIC" if ctx.method == "lca" else "Highest silhouette"
    k_hint.caption(f"{criterion} at K = {best}.")


# ---------------------------------------------------------------- heading
def facts(ctx: Context) -> str:
    s = ctx.fit.stats
    parts = []
    if ctx.method == "lca":
        parts += [f"BIC <b>{s['bic']:,.0f}</b>", f"entropy <b>{s['entropy']:.2f}</b>"]
    if pd.notna(s.get("silhouette_jaccard")):
        parts.append(f"silhouette <b>{s['silhouette_jaccard']:.2f}</b>")
    indicators = f"<b>{len(ctx.cols)}</b> indicators"
    notes = ([f"{len(ctx.constant)} constant"] if ctx.constant else []) + \
            ([f"{len(ctx.dropped)} redundant dropped"] if ctx.dropped else [])
    if notes:
        indicators += f" ({', '.join(notes)})"
    parts += [indicators, "seed 42"]
    stability = ctx.stability()
    if stability is not None:
        parts.append(f"stability ARI <b>{stability['mean_ari']:.2f}</b>")
    if ctx.n_classes < ctx.k:
        parts.append(f"asked for {ctx.k} classes, found {ctx.n_classes}")
    shares = list(ctx.fit.sizes / ctx.fit.sizes.sum())
    sizes = " / ".join(str(int(v)) for v in ctx.fit.sizes)
    return (f'<div class="zfacts">{" · ".join(parts)}</div>'
            f'<div class="zfacts" style="margin-top:6px">{split_row(shares, CLASS_COLORS, size=12)}'
            f'&nbsp; households by class: {sizes}</div>')


head, action = st.columns([5, 2], vertical_alignment="bottom")
with head:
    st.title(f"{ctx.method_label}, {ctx.n_classes} classes")
    html(facts(ctx))
with action:
    if ctx.stability() is None:
        if st.button(f"Check stability ({validation.minutes(ctx.bootstrap_minutes())})", key="run_stability_head",
                     width="stretch"):
            with st.spinner(f"Refitting on {ctx.n_bootstrap} resamples"):
                ctx.run_stability()
            st.rerun()

tabs = st.tabs(["Profiles", "Choose K and compare", "Validation", "Data and indicators", "Genetic search"])
with tabs[0]:
    profiles.render(ctx)
with tabs[1]:
    model_choice.render(ctx)
with tabs[2]:
    validation.render(ctx)
with tabs[3]:
    data.render(ctx)
with tabs[4]:
    search.render(ctx)
