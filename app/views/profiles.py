"""Profiles tab: who is in each class and which deprivations set it apart."""

import numpy as np
import pandas as pd
import streamlit as st

from common import BORDERLINE, MIN_DEPRIVED, RR_HIGH, Context
from ui import class_color, html, needs_grid, profile_grid
from zakat_mpi.indicators import INDICATOR_GROUPS, label, suggest_interventions


def class_headers(ctx: Context) -> list:
    n = len(ctx.fit.labels)
    headers = []
    for i, name in enumerate(ctx.class_names):
        size = int(ctx.fit.sizes[i])
        subtitle = [f"{size} households, {size / n:.0%}"]
        if ctx.fit.membership is not None:
            certain = ctx.fit.membership[ctx.fit.labels == i, i]
            subtitle[0] += f", {int((certain < BORDERLINE).sum())} borderline"
        subtitle.append(highest_risk(ctx, name))
        headers.append({"name": f"{name}: {ctx.archetypes[i]}", "subtitle": subtitle, "color": class_color(i)})
    return headers


def short(col: str) -> str:
    """Indicator label without its Malay gloss, e.g. 'Religion' for 'Religion (agama)'."""
    return label(col).split(" (")[0]


def highest_risk(ctx: Context, name: str, n: int = 3) -> str:
    marked = ctx.rr.loc[name][ctx.elevated.loc[name]].sort_values(ascending=False)
    if marked.empty:
        return "No indicator at 1.5 times the sample rate"
    return "Highest: " + ", ".join(f"{short(col)}\u00a0×{rr:.1f}" for col, rr in marked.head(n).items())


def indicator_groups(ctx: Context) -> list:
    groups = []
    for domain, items in INDICATOR_GROUPS.items():
        rows = [(lab, None, None, "No household is deprived on this indicator") if col in ctx.constant
                and ctx.irp[col].max() == 0 else (lab, list(ctx.irp[col]), list(ctx.rr[col]), list(ctx.elevated[col]))
                for col, lab in items if col in ctx.cols]
        if rows:
            groups.append((domain, rows))
    return groups


def class_needs(ctx: Context) -> list:
    needs = []
    observed = [col for col, rate in zip(ctx.cols, ctx.X.mean(axis=0)) if rate > 0]  # RR is undefined at rate 0
    for i, name in enumerate(ctx.class_names):
        rr = ctx.rr.loc[name, observed]
        high = rr[ctx.elevated.loc[name, observed]].sort_values(ascending=False)
        low = rr[rr < 1 / RR_HIGH].sort_values()
        needs.append({"name": f"{name}: {ctx.archetypes[i]}", "color": class_color(i),
                      "high": [(label(c), v) for c, v in high.items()],
                      "low": [label(c) for c in low.index],
                      "aid": suggest_interventions(list(high.index))})
    return needs


def borderline_table(ctx: Context) -> pd.DataFrame:
    probs = ctx.fit.membership
    top = probs.max(axis=1)
    mask = top < BORDERLINE
    order = np.argsort(-probs, axis=1)
    table = pd.DataFrame({
        "Household (R)": ctx.df["R"].values[mask] if "R" in ctx.df else np.flatnonzero(mask),
        "Class": [f"Class {c + 1}" for c in ctx.fit.labels[mask]],
        "Probability": top[mask],
        "Next most likely": [f"Class {c + 1}" for c in order[mask, 1]],
        "Its probability": probs[mask][np.arange(mask.sum()), order[mask, 1]],
    })
    return table.sort_values("Probability").reset_index(drop=True)


def render(ctx: Context) -> None:
    html(profile_grid(class_headers(ctx), indicator_groups(ctx)))
    html('<p class="znote">Each row of ten figures is one class; the filled figures are the share of that class '
         'deprived on the indicator. A mark such as ×2.0 is the relative risk: the class is deprived at twice the '
         f'sample rate. Marks appear at {RR_HIGH} or more when at least {MIN_DEPRIVED} of the class\'s households are '
         'deprived, and those indicators are set in bold. Class names come from the domains of the marked '
         'indicators.</p>')

    st.subheader("What each class needs")
    html(needs_grid(class_needs(ctx)))

    if ctx.fit.membership is not None:
        table = borderline_table(ctx)
        with st.expander(f"Borderline households: {len(table)} with a class probability under {BORDERLINE:.0%}"):
            st.caption("Latent class analysis gives each household a probability of belonging to each class. "
                       "These households sit between classes, so their assignment is uncertain.")
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={"Probability": st.column_config.NumberColumn(format="%.2f"),
                                        "Its probability": st.column_config.NumberColumn(format="%.2f")})

    with st.expander("About the method"):
        st.markdown(METHOD_NOTES)


METHOD_NOTES = """
Each household is coded 1 on an indicator when it is deprived and 0 when it is not. The clustering works on
these 0/1 vectors instead of a single averaged score, so a class can be read as a set of specific deprivations.

- **Latent class analysis** gives each household a probability of belonging to each class; the number of
  classes is chosen by BIC (lower is better). Uncertain households show up as borderline.
- **K-Modes** uses cluster centres that are actual 0/1 profiles, unlike K-Means centres such as "0.5 toilets".
- **Hierarchical clustering** uses Jaccard distance, which counts shared deprivations and ignores shared
  absences, or Ward linkage on MCA coordinates.
- **Indicators** are compared with tetrachoric correlation, the correlation suited to binary variables.
  One of each pair above 0.9 can be dropped from the sidebar.
- **Profiles** show the share of each class deprived on each indicator (item response probability) and that
  share divided by the sample rate (relative risk). A relative risk of 1.5 or more, with at least 5 households of
  the class deprived, marks an indicator for the class and maps it to a type of zakat assistance.
- **Validation**: bootstrap stability refits the model on subsamples of 80% of households, drawn without
  replacement, and compares the partitions with the adjusted Rand index (above 0.7 is stable). External
  validation cross-tabulates the classes with a survey variable that is not an indicator, such as the
  urban/rural stratum, using χ² and Cramér's V.

Results depend on the number of classes and the indicators used. All fits use the seed 42.

References: Alkire, S. & Foster, J. (2011). Counting and multidimensional poverty measurement.
Vermunt, J.K. & Magidson, J. (2002). Latent class cluster analysis.
Huang, Z. (1998). Extensions to the k-means algorithm for clustering large data sets with categorical values.
"""
