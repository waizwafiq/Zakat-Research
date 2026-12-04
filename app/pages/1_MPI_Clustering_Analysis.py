"""
MPI Clustering Analysis

Experimental design for clustering binary/categorical deprivation data from
the Multidimensional Poverty Index (MPI) survey.

The page follows four phases:
- Phase 1: Data audit (binary matrix, tetrachoric correlation, feature selection)
- Phase 2: Distance metrics for binary data (Jaccard, Hamming, Dice)
- Phase 3: Clustering models (K-Modes, LCA, hierarchical clustering on MCA,
  model comparison, genetic-algorithm search)
- Phase 4: Validation (bootstrap stability, external validation, cluster profiles)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pyreadstat
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from zakat_mpi.features import (
    tetrachoric_correlation_matrix,
    identify_redundant_features,
    perform_mca,
    get_binary_columns,
    binarize_dataframe
)
from zakat_mpi.profiling import (
    calculate_item_response_probabilities,
    calculate_relative_risk_ratios,
    generate_cluster_profiles
)
from zakat_mpi.validation import (
    bootstrap_stability_analysis,
    external_validation
)
from zakat_mpi.models import LatentClassModel, KModesModel, HierarchicalJaccardModel
from zakat_mpi.config import MPI_SURVEY_FILE

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="MPI Clustering Analysis | ZE-Workbench",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# DATA LOADING
# =============================================================================
DATA_FILE = MPI_SURVEY_FILE

@st.cache_data
def load_mpi_data():
    """Load and cache the MPI dataset."""
    df, meta = pyreadstat.read_sav(str(DATA_FILE))
    return df, meta

# Load data
df, meta = load_mpi_data()

# =============================================================================
# FEATURE GROUPINGS (Based on MPI Framework)
# =============================================================================
# Define feature groups based on MPI dimensions and Maqasid Syariah
# Column names match the actual SPSS variable names
FEATURE_GROUPS = {
    'Economic (Income & Employment)': [
        'PendapatanbulananpurataisirumahkurangdaripadaPGK',  # Income below PGK
        'Isirumahtidakmampumenyewadanmemilikirumah'  # Cannot afford rent/own home
    ],
    'Living Standards (Housing)': [
        'Keadaantempattinggalusangataumulaiburuk',  # Dilapidated housing
        'Lebih2ahliisirumahbilik',  # Overcrowding
        'Menggunakantandasselaindaripadatandaspam',  # No flush toilet
        'TiadakemudahanKutipanSampah',  # No waste collection
        'Semuaahliisirumahsamaadatidakmenggunakanpengangkutanpersendirian'  # No private transport
    ],
    'Digital & Communication': [
        'Tidakmemilikitelefontaliantetapatautelefonbimbit',  # No phone
        'Tidakdapatmengaksesinternet',  # No internet access
        'TidakmendapatkemudahanawamTeknologiICT'  # No ICT facilities
    ],
    'Education': [
        'Semuaahliisirumahberumur1760tahunmempunyaikurangdaripada11tahunp',  # Low education
        'Kanakkanakantara616tahunyangtidakbersekolah'  # Children not in school
    ],
    'Maqasid Syariah': [
        'Pemeliharaanagama',  # Preservation of religion
        'Pemeliharaanakal',  # Preservation of intellect
        'Pemeliharaannyawa',  # Preservation of life
        'Pemeliharaanketurunan',  # Preservation of lineage
        'Pemeliharaanharta'  # Preservation of wealth
    ],
    'Food & Health': [
        'Pengambilanmakanankurangdaripadatiga3kalisehari',  # Less than 3 meals/day
        'Selaindaripadabekalanairterawatdidalamrumahdanpaipairawampaipber',  # No treated water
        'IndikatorKemudahanJarakkepadakemudahankesihatanmelebihi3kmdantia'  # Health facility >3km
    ]
}

# Short display names for visualization
COLUMN_SHORT_NAMES = {
    'PendapatanbulananpurataisirumahkurangdaripadaPGK': 'Income < PGK',
    'Isirumahtidakmampumenyewadanmemilikirumah': 'Housing Afford',
    'Keadaantempattinggalusangataumulaiburuk': 'Dilapidated',
    'Lebih2ahliisirumahbilik': 'Overcrowding',
    'Menggunakantandasselaindaripadatandaspam': 'No Flush Toilet',
    'TiadakemudahanKutipanSampah': 'No Waste Collect',
    'Semuaahliisirumahsamaadatidakmenggunakanpengangkutanpersendirian': 'No Transport',
    'Tidakmemilikitelefontaliantetapatautelefonbimbit': 'No Phone',
    'Tidakdapatmengaksesinternet': 'No Internet',
    'TidakmendapatkemudahanawamTeknologiICT': 'No ICT',
    'Semuaahliisirumahberumur1760tahunmempunyaikurangdaripada11tahunp': 'Low Education',
    'Kanakkanakantara616tahunyangtidakbersekolah': 'Child No School',
    'Pemeliharaanagama': 'Maqasid: Religion',
    'Pemeliharaanakal': 'Maqasid: Intellect',
    'Pemeliharaannyawa': 'Maqasid: Life',
    'Pemeliharaanketurunan': 'Maqasid: Lineage',
    'Pemeliharaanharta': 'Maqasid: Wealth',
    'Pengambilanmakanankurangdaripadatiga3kalisehari': 'Food < 3 meals',
    'Selaindaripadabekalanairterawatdidalamrumahdanpaipairawampaipber': 'No Clean Water',
    'IndikatorKemudahanJarakkepadakemudahankesihatanmelebihi3kmdantia': 'Health > 3km'
}

# Helper function to get short display name
def get_short_name(col):
    """Get short display name for a column."""
    return COLUMN_SHORT_NAMES.get(col, col[:20] + '...' if len(col) > 20 else col)

# All binary deprivation indicators (from predefined groups)
ALL_INDICATORS = [col for cols in FEATURE_GROUPS.values() for col in cols if col in df.columns]

# Fallback: if no predefined indicators found, detect binary columns automatically
if not ALL_INDICATORS:
    ALL_INDICATORS = get_binary_columns(df)

# Create short names list for display
ALL_INDICATORS_SHORT = [get_short_name(col) for col in ALL_INDICATORS]

# =============================================================================
# SIDEBAR NAVIGATION
# =============================================================================
st.sidebar.title("MPI Clustering Analysis")
st.sidebar.caption("Clustering workflow for binary deprivation data")
st.sidebar.divider()

phase = st.sidebar.radio(
    "Analysis Phase",
    [
        "Overview",
        "Phase 1: Data Audit",
        "Phase 2: Distance Metrics",
        "Phase 3: Clustering Models",
        "Phase 4: Validation",
        "Final Report"
    ],
    label_visibility="collapsed"
)

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def compute_distance_matrix(X, metric='jaccard'):
    """Compute pairwise distance matrix."""
    if metric == 'jaccard':
        dist = pdist(X, metric='jaccard')
    elif metric == 'hamming':
        dist = pdist(X, metric='hamming')
    elif metric == 'dice':
        dist = pdist(X, metric='dice')
    else:
        dist = pdist(X, metric='jaccard')
    # Handle NaN values
    dist = np.nan_to_num(dist, nan=0.0)
    return squareform(dist)


def silhouette_with_precomputed(X, labels, metric='jaccard'):
    """Calculate silhouette score with precomputed distance matrix."""
    try:
        dist_matrix = compute_distance_matrix(X, metric)
        return silhouette_score(dist_matrix, labels, metric='precomputed')
    except:
        return np.nan


# =============================================================================
# OVERVIEW PAGE
# =============================================================================
if phase == "Overview":
    st.title("MPI Clustering Analysis")
    st.caption("Experimental design for zakat eligibility assessment")

    st.markdown("""
    ---
    ### Context

    The clusters are meant to inform zakat eligibility and the type of assistance offered, so a
    misleading clustering has a direct cost: an eligible household could be missed, or funds could
    go to the wrong kind of aid. The methods below were chosen for the structure of this data: binary
    yes/no deprivation indicators grouped under the **Maqasid Syariah** framework.

    ---
    ### Why not K-Means?

    K-Means with Euclidean distance assumes continuous features, and these indicators are binary:

    1. The mean of a binary column is a proportion, so a K-Means centroid does not describe any household
    2. Euclidean distance between binary vectors is the square root of the number of mismatches: it takes few distinct values and counts a shared absence of deprivation the same as a shared deprivation
    3. K-Means favours compact, spherical clusters, which there is no reason to expect here

    ---
    ### Methodology overview
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        #### Phase 1: Data audit
        - Represent each household as a binary deprivation vector
        - Tetrachoric correlations between indicators
        - Grouping of indicators by domain
        - Identification of redundant indicators

        #### Phase 2: Distance metrics
        - Jaccard distance (asymmetric: ignores shared non-deprivation)
        - Hamming distance (symmetric)
        - Similarity based on shared deprivations, not on shared absence of deprivation
        """)

    with col2:
        st.markdown("""
        #### Phase 3: Clustering models
        - **Model A**: K-Modes (cluster centres are actual 0/1 profiles)
        - **Model B**: LCA (probability of class membership)
        - **Model C**: Hierarchical clustering on MCA coordinates

        #### Phase 4: Validation
        - Bootstrap stability (ARI)
        - External validation (Cramér's V)
        - Maqasid Syariah profiling
        - Suggested intervention for each cluster
        """)

    # Summary table
    st.divider()
    st.subheader("Summary: Why Each Approach Was Chosen")

    summary_data = pd.DataFrame({
        'Approach': [
            'Binary Vectors',
            'Jaccard Distance',
            'Latent Class Analysis',
            'K-Modes (not K-Means)',
            'Maqasid Profiling'
        ],
        'Reason': [
            'Poverty here is a set of specific deprivations; one averaged score hides which ones a household has.',
            'Households count as similar when they share deprivations, not when they share the absence of them.',
            'Gives each household a probability of belonging to each class, so uncertain cases are visible.',
            'K-Means centres are averages such as "0.5 toilets"; K-Modes centres are actual 0/1 profiles.',
            'Checks that the type of zakat assistance (cash, education, housing) matches the deprivation a cluster shows.'
        ]
    })
    st.dataframe(summary_data, use_container_width=True, hide_index=True)

    st.divider()

    # Data Summary
    st.subheader("Dataset Summary")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Observations (N)", len(df))
    col2.metric("Total Variables", len(df.columns))
    col3.metric("Binary Indicators (P)", len(ALL_INDICATORS))
    col4.metric("Feature Groups", len(FEATURE_GROUPS))

    # Feature groups table
    st.subheader("Feature Groups (Multi-View Structure)")

    groups_data = []
    for group, features in FEATURE_GROUPS.items():
        available = [f for f in features if f in df.columns]
        groups_data.append({
            'Domain': group,
            'Variables': ', '.join(available),
            'Count': len(available)
        })

    groups_df = pd.DataFrame(groups_data)
    st.dataframe(groups_df, use_container_width=True, hide_index=True)

    # Mathematical formulation
    st.subheader("Mathematical Formulation")

    st.latex(r"""
    X \in \{0, 1\}^{N \times P} \quad \text{where} \quad
    x_{ij} = \begin{cases}
    1 & \text{if household } i \text{ is deprived in indicator } j \\
    0 & \text{otherwise}
    \end{cases}
    """)

# =============================================================================
# PHASE 1: DATA AUDIT
# =============================================================================
elif phase == "Phase 1: Data Audit":
    st.title("Phase 1: Data Audit")
    st.caption("Binary representation of the indicators and their correlations")

    # Sub-navigation
    audit_section = st.radio(
        "Section",
        ["1.1 Binary Matrix", "1.2 Tetrachoric Correlation", "1.3 Feature Selection"],
        horizontal=True,
        label_visibility="collapsed"
    )

    # Get binary columns and create binary matrix
    binary_cols = [col for col in ALL_INDICATORS if col in df.columns]
    X_binary = binarize_dataframe(df, binary_cols)

    # -------------------------------------------------------------------------
    if audit_section == "1.1 Binary Matrix":
        st.subheader("1.1 Binary Deprivation Matrix")

        st.info("""
        **Deprivation vectors**

        Indicators such as income below the poverty line (PGK), no waste collection and the Maqasid
        intellect indicator are binary: a household is either deprived (1) or not deprived (0).

        Each household is therefore a vector of 0s and 1s, for example
        - **Household A:** `[1, 0, 1, ...]` (income below PGK, has a toilet, no internet, ...)
        """)

        with st.expander("Why not just average these into a single Poverty Score?", expanded=False):
            st.warning("""
            Averaging the 0s and 1s into a single poverty score loses the type of deprivation.

            If family X lacks **food** but has a **phone**, and family Y has **food** but no **phone**, both can
            get the same score. For zakat they are very different cases: X is food insecure, Y is not connected.

            The data is therefore kept as vectors (patterns of deprivation), and the clustering works on those
            patterns rather than on a score computed too early.
            """)

        # Show binary matrix preview
        st.markdown("#### Binary Deprivation Matrix Preview")
        st.dataframe(X_binary.head(20), use_container_width=True, height=400)

        # Summary statistics
        st.markdown("#### Deprivation Rates by Indicator")

        deprivation_rates = X_binary.mean().sort_values(ascending=False)
        rates_df = pd.DataFrame({
            'Indicator': [get_short_name(col) for col in deprivation_rates.index],
            'Full Name': deprivation_rates.index,
            'Deprivation Rate': deprivation_rates.values,
            'N Deprived': (X_binary.sum()).astype(int).values,
            'N Non-Deprived': (len(X_binary) - X_binary.sum()).astype(int).values
        })

        col1, col2 = st.columns([1, 2])

        with col1:
            st.dataframe(rates_df, use_container_width=True, hide_index=True)

        with col2:
            fig = px.bar(
                rates_df,
                x='Indicator',
                y='Deprivation Rate',
                title='Deprivation Rate by Indicator',
                color='Deprivation Rate',
                color_continuous_scale='YlOrRd'
            )
            fig.update_layout(height=400, xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)

        # Feature group breakdown
        st.markdown("#### Deprivation by Feature Group")

        group_rates = []
        for group, features in FEATURE_GROUPS.items():
            available = [f for f in features if f in X_binary.columns]
            if available:
                mean_rate = X_binary[available].mean().mean()
                group_rates.append({'Group': group, 'Mean Deprivation Rate': mean_rate})

        group_df = pd.DataFrame(group_rates)

        if len(group_df) > 0:
            fig = px.bar(
                group_df,
                x='Group',
                y='Mean Deprivation Rate',
                title='Mean Deprivation Rate by Domain',
                color='Mean Deprivation Rate',
                color_continuous_scale='Reds'
            )
            fig.update_layout(height=350, xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No feature groups found matching the data columns.")

    # -------------------------------------------------------------------------
    elif audit_section == "1.2 Tetrachoric Correlation":
        st.subheader("1.2 Tetrachoric Correlation Analysis")

        st.info("""
        **Why tetrachoric correlation?**

        Pearson correlation understates the association between binary variables. Tetrachoric
        correlation estimates the correlation between the continuous latent variables assumed to
        underlie each pair of binary indicators. Pairs with |r| > 0.9 are close to redundant, and one
        indicator from each pair should be dropped before clustering.
        """)

        # Select variables
        selected_vars = st.multiselect(
            "Select Variables for Analysis",
            binary_cols,
            default=binary_cols[:min(15, len(binary_cols))]
        )

        if len(selected_vars) >= 2:
            with st.spinner("Computing tetrachoric correlation matrix..."):
                tetra_corr = tetrachoric_correlation_matrix(X_binary, selected_vars)

            # Heatmap
            fig = px.imshow(
                tetra_corr,
                text_auto='.2f',
                color_continuous_scale='RdBu_r',
                aspect="auto",
                zmin=-1, zmax=1,
                title="Tetrachoric Correlation Matrix"
            )
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)

            # Redundant pairs
            st.markdown("#### Highly Correlated Pairs (|r| > 0.9)")

            threshold = st.slider("Redundancy Threshold", 0.7, 0.99, 0.9, 0.05)
            redundant = identify_redundant_features(tetra_corr, threshold=threshold)

            if redundant:
                redundant_df = pd.DataFrame(
                    redundant,
                    columns=['Variable 1', 'Variable 2', 'Correlation']
                )
                st.dataframe(redundant_df, use_container_width=True, hide_index=True)
                st.warning(f"Found {len(redundant)} redundant pairs. Consider removing one from each pair.")
            else:
                st.success("No highly redundant pairs found at the current threshold.")
        else:
            st.info("Select at least 2 variables for correlation analysis.")

    # -------------------------------------------------------------------------
    elif audit_section == "1.3 Feature Selection":
        st.subheader("1.3 Feature Selection for Clustering")

        st.info("""
        **Selection criteria:**

        1. Drop one indicator from each pair with correlation > 0.9 (redundant information)
        2. Drop indicators with near-zero variance (they cannot separate households)
        3. Keep every indicator domain represented
        """)

        # Compute redundancy
        with st.spinner("Analyzing feature redundancy..."):
            tetra_corr = tetrachoric_correlation_matrix(X_binary, binary_cols)
            redundant = identify_redundant_features(tetra_corr, threshold=0.9)

        # Features to remove
        remove_candidates = set()
        for v1, v2, corr in redundant:
            var1 = X_binary[v1].var()
            var2 = X_binary[v2].var()
            remove_candidates.add(v2 if var1 >= var2 else v1)

        recommended = [c for c in binary_cols if c not in remove_candidates]

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Variables to Remove")
            if remove_candidates:
                for v in remove_candidates:
                    st.write(f"- {v}")
            else:
                st.success("No variables need to be removed.")

        with col2:
            st.markdown("#### Recommended Variables")
            st.write(f"**{len(recommended)}** variables selected:")
            for v in recommended:
                st.write(f"- {v}")

        # Store in session state
        st.session_state.selected_features = recommended
        st.session_state.X_binary = X_binary[recommended]

        st.success(f"Feature selection complete. {len(recommended)} features saved for clustering.")

# =============================================================================
# PHASE 2: DISTANCE METRICS
# =============================================================================
elif phase == "Phase 2: Distance Metrics":
    st.title("Phase 2: Distance Metrics for Binary Data")
    st.caption("Why Jaccard distance suits deprivation indicators")

    # Get binary data
    binary_cols = [col for col in ALL_INDICATORS if col in df.columns]
    X_binary = binarize_dataframe(df, binary_cols)
    X_array = X_binary.values.astype(float)

    st.info("""
    Clustering needs a measure of how close household A is to household B. For zakat, what matters
    is which **deprivations** two households share; similarity between non-deprived households is of
    little use.
    """)

    # Educational example - Hospital Triage Analogy
    with st.expander("Why shared non-deprivation is ignored", expanded=True):
        st.markdown("""
        Poverty indicators are unbalanced: most households are not deprived on most indicators. An
        analogy from emergency triage shows why that matters.

        - **Patient A** has no symptoms.
        - **Patient B** has no symptoms.
        - **Patient C** has a broken leg.
        - **Patient D** has had a heart attack.

        A similarity measure that counts matching absences rates A and B as identical, since they match
        on every symptom, so they form the tightest cluster in the data. That cluster is of no use to the
        emergency room, which needs to tell C (orthopaedics) apart from D (cardiology).

        **Non-deprived households are the healthy patients.** If "not deprived" (0) counts as a shared
        trait, much of the clustering effort goes into grouping households without deprivations, and the
        differences between deprived households get less weight.
        """)

    # Mathematical explanation
    with st.expander("Worked example: symmetric vs. asymmetric similarity", expanded=False):
        st.markdown("""
        Four hypothetical households on five indicators:

        - **Non-deprived 1:** `[0, 0, 0, 0, 0]`
        - **Non-deprived 2:** `[0, 0, 0, 0, 0]`
        - **Deprived A:** `[1, 1, 0, 0, 0]` (lacks food, lacks income)
        - **Deprived B:** `[0, 0, 1, 1, 0]` (lacks education, lacks internet)

        ---

        #### Symmetric similarity (simple matching)

        Counts every match, whether 1-1 or 0-0.

        - **Non-deprived 1 vs. 2:** 5 of 5 positions match, **similarity 1.0**
        - **Deprived A vs. B:** 1 of 5 positions match (the last 0), **similarity 0.2**

        The two non-deprived households form the tightest pair, and the deprived households look like
        scattered noise because they differ from each other.

        ---

        #### Asymmetric similarity (Jaccard)

        Ignores 0-0 matches and asks: of the deprivations either household has, what share do they have in common?

        - **Non-deprived 1 vs. 2:** neither has a deprivation, so the Jaccard index is 0/0 and the pair carries no information.
        - **Deprived A vs. B:** they share 0 of 4 deprivations, **similarity 0**: two different kinds of deprivation.

        Only the 1s (deprivations) drive the result, so the large number of non-deprived responses does not.

        ---

        #### What this means for zakat

        If 0-0 matches count as similarity:

        1. **Deprived households get merged.** The many zeros dominate, so a hardcore-poor household and a
           near-poor household can land in one broad "generally poor" cluster although one needs food and
           the other needs a laptop.

        2. **Assistance cannot be matched to need.** Zakat assistance depends on why a household is poor:
           - a cluster defined by `Income=1` points to cash assistance (*fakir/miskin*)
           - a cluster defined by `Debt=1` points to debt relief (*al-gharimin*)
           - a cluster with `Education=0` (not deprived) should not receive scholarship funds

        Ignoring 0-0 matches keeps the model focused on deficits, so each cluster corresponds to a specific
        need that zakat can address.
        """)

    # Distance metric explanations
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        #### Hamming distance
        **Symmetric**

        Share of positions where two vectors differ.

        **Use when** a shared absence of deprivation (0-0) is as informative as a shared deprivation (1-1).
        """)
        st.latex(r"d_H(x_i, x_k) = \frac{1}{P}\sum_{j=1}^P |x_{ij} - x_{kj}|")

    with col2:
        st.markdown("""
        #### Jaccard distance
        **Asymmetric**

        Uses only the deprivations at least one household has; shared non-deprivations are ignored.

        **Use when** shared deprivations matter more than shared absences, as in poverty data.
        """)
        st.latex(r"d_J(x_i, x_k) = 1 - \frac{|M_{11}|}{|M_{01}| + |M_{10}| + |M_{11}|}")

    with col3:
        st.markdown("""
        #### Dice distance
        **Asymmetric**

        Like Jaccard, but counts shared deprivations twice, so overlaps weigh more.

        **Use when** the overlap between deprivation sets should count for more than their total size.
        """)
        st.latex(r"d_D(x_i, x_k) = 1 - \frac{2|M_{11}|}{2|M_{11}| + |M_{01}| + |M_{10}|}")

    # Detailed Jaccard explanation
    with st.expander("How Jaccard treats 0-0 and 1-1 matches", expanded=False):
        st.markdown("""
        **Coding.** In this dataset 0 means not deprived (has a toilet, income, food) and 1 means deprived
        (no toilet, no income, no food). In many datasets the two values of a binary variable are
        symmetric, like two colours. Here they are not: a 0 says there is no problem in that area, and a 1
        says there is.

        ---

        **0-0 matches.** Two well-off families, A and B, both have income, a toilet, food and internet:
        `[0, 0, 0, 0]`. Euclidean distance or simple matching rates them identical (4 of 4 matches).
        Because most households are not deprived on most indicators, 0-0 matches like this dominate the
        similarity scores, and the algorithm spends its effort grouping families that do not need zakat.

        ---

        **1-1 matches.** Two families, X and Y, both have no income (1), a toilet (0), no food (1) and
        internet (0). Jaccard ignores the shared 0s (toilet, internet) and counts the shared 1s (no
        income, no food), so X and Y are identical because they share the same deprivations.

        ---

        **Effect on the clusters.** Without Jaccard, a broad "generally poor" cluster can form that mixes
        families lacking food with families lacking education, only because neither has all zeros. With
        Jaccard, families are grouped by the specific deprivation they share:

        - a cluster where everyone has `1` on **income** suggests cash assistance
        - a cluster where everyone has `1` on **education** suggests scholarships

        In short, simple matching calls two families similar because both own shoes; Jaccard calls them
        similar because both have a broken leg.
        """)

    st.divider()

    # Distance matrix comparison
    st.subheader("Distance Matrix Comparison")

    # Subsample for visualization
    n_sample = min(100, len(X_array))
    sample_idx = np.random.RandomState(42).choice(len(X_array), n_sample, replace=False)
    X_sample = X_array[sample_idx]

    with st.spinner("Computing distance matrices..."):
        dist_hamming = compute_distance_matrix(X_sample, 'hamming')
        dist_jaccard = compute_distance_matrix(X_sample, 'jaccard')
        dist_dice = compute_distance_matrix(X_sample, 'dice')

    # Heatmaps
    col1, col2, col3 = st.columns(3)

    with col1:
        fig = px.imshow(
            dist_hamming,
            color_continuous_scale='Viridis',
            title='Hamming Distance',
            aspect='equal'
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.imshow(
            dist_jaccard,
            color_continuous_scale='Viridis',
            title='Jaccard Distance',
            aspect='equal'
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col3:
        fig = px.imshow(
            dist_dice,
            color_continuous_scale='Viridis',
            title='Dice Distance',
            aspect='equal'
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    # Distribution comparison
    st.subheader("Distance Distribution Analysis")

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=dist_hamming.flatten(), name='Hamming', opacity=0.7, nbinsx=50))
    fig.add_trace(go.Histogram(x=dist_jaccard.flatten(), name='Jaccard', opacity=0.7, nbinsx=50))
    fig.add_trace(go.Histogram(x=dist_dice.flatten(), name='Dice', opacity=0.7, nbinsx=50))
    fig.update_layout(
        barmode='overlay',
        title='Distribution of Pairwise Distances',
        xaxis_title='Distance',
        yaxis_title='Frequency',
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

    # Summary statistics
    st.subheader("Distance Statistics")

    stats_data = []
    for name, dist in [('Hamming', dist_hamming), ('Jaccard', dist_jaccard), ('Dice', dist_dice)]:
        flat = dist[np.triu_indices_from(dist, k=1)]
        stats_data.append({
            'Metric': name,
            'Mean': f"{flat.mean():.4f}",
            'Std': f"{flat.std():.4f}",
            'Min': f"{flat.min():.4f}",
            'Max': f"{flat.max():.4f}",
            'Median': f"{np.median(flat):.4f}"
        })

    st.dataframe(pd.DataFrame(stats_data), use_container_width=True, hide_index=True)

    st.markdown("""
    ---
    **Recommendation:** use **Jaccard distance** for the MPI deprivation data, because it
    - ignores mutual non-deprivation (two households that both have internet say little about each other)
    - is driven by shared deprivation patterns
    - matches the asymmetric meaning of 0 and 1 in poverty indicators
    """)

# =============================================================================
# PHASE 3: CLUSTERING MODELS
# =============================================================================
elif phase == "Phase 3: Clustering Models":
    st.title("Phase 3: Clustering Models")
    st.caption("K-Modes, latent class analysis and hierarchical clustering for binary data")

    # Get binary data
    binary_cols = [col for col in ALL_INDICATORS if col in df.columns]
    X_binary = binarize_dataframe(df, binary_cols)
    X_array = X_binary.values.astype(float)

    # Model selection
    model_tab = st.radio(
        "Select Model",
        ["A. K-Modes", "B. Latent Class Analysis", "C. Hierarchical + MCA", "D. Model Comparison", "E. AutoML Optimizer"],
        horizontal=True,
        label_visibility="collapsed"
    )

    # -------------------------------------------------------------------------
    if model_tab == "A. K-Modes":
        st.subheader("Model A: K-Modes Clustering")

        st.info("""
        **K-Modes** partitions categorical data. Each cluster centre is the mode (most frequent value)
        of each indicator rather than the mean.
        """)

        with st.expander("Why not K-Means?", expanded=True):
            st.warning("""
            **K-Means uses the mean of a cluster as its centre.**

            If 50 of the 100 families in a cluster have a toilet and 50 do not, the centre has
            **0.5 toilets**. That describes no actual household and makes the centre hard to interpret.

            ---

            **K-Modes** uses the mode instead. If most families in a cluster lack education, the centre of
            that cluster is "lacks education". Every centre is a real 0/1 profile, for example *families
            who live in cities but have no education*.
            """)

        col1, col2 = st.columns([1, 2])

        with col1:
            st.markdown("#### Configuration")
            k_kmodes = st.slider("Number of Clusters (K)", 2, 10, 4, key="kmodes_k")
            distance_metric = st.selectbox(
                "Distance Metric",
                ['jaccard', 'hamming', 'dice'],
                index=0
            )
            init_method = st.selectbox(
                "Initialization",
                ['huang', 'cao', 'random'],
                help="Huang: frequency-based, Cao: diversity-maximizing"
            )
            n_init = st.slider("Random Initializations", 5, 50, 10)

            run_kmodes = st.button("Run K-Modes", type="primary", use_container_width=True)

        with col2:
            if run_kmodes:
                with st.spinner("Running K-Modes clustering..."):
                    model = KModesModel()
                    model.set_params(
                        n_clusters=k_kmodes,
                        distance_metric=distance_metric,
                        init_method=init_method,
                        n_init=n_init
                    )
                    labels = model.fit_predict(X_array)

                # Store results
                st.session_state.kmodes_labels = labels
                st.session_state.kmodes_model = model

                st.success(f"K-Modes completed with {k_kmodes} clusters.")

                # Cluster sizes
                sizes = pd.Series(labels).value_counts().sort_index()
                sizes_df = pd.DataFrame({
                    'Cluster': [f'Cluster {k}' for k in sizes.index],
                    'Count': sizes.values,
                    'Proportion': (sizes.values / len(labels) * 100).round(1)
                })

                st.markdown("#### Cluster Distribution")
                st.dataframe(sizes_df, use_container_width=True, hide_index=True)

                # Cluster modes heatmap
                st.markdown("#### Cluster Modes (Centroids)")
                modes = model.get_cluster_modes()
                short_cols = [get_short_name(c) for c in binary_cols]
                modes_df = pd.DataFrame(modes, columns=short_cols)
                modes_df.index = [f'Cluster {i}' for i in range(k_kmodes)]

                fig = px.imshow(
                    modes_df,
                    text_auto='.0f',
                    color_continuous_scale='YlOrRd',
                    aspect='auto',
                    title='Cluster Modes (1 = Deprived, 0 = Non-Deprived)'
                )
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)

                # Metrics
                try:
                    sil = silhouette_with_precomputed(X_array, labels, distance_metric)
                    st.metric("Silhouette Score (Jaccard)", f"{sil:.4f}")
                except:
                    pass

    # -------------------------------------------------------------------------
    elif model_tab == "B. Latent Class Analysis":
        st.subheader("Model B: Latent Class Analysis (LCA)")

        st.info("""
        **Latent class analysis** is a probabilistic model: it assumes unobserved classes of poverty
        generate the observed indicator responses. It is widely used for clustering categorical survey data.
        """)

        with st.expander("How LCA works", expanded=True):
            st.markdown("""
            A doctor never observes flu directly, only fever, cough and fatigue.

            - **Symptoms** = the observed indicators (income below PGK, no internet, ...)
            - **Disease** = the latent class (e.g. hardcore poor vs. situational poor)

            ---

            **Why LCA suits zakat data:**

            1. It gives each household a **probability of class membership**. Instead of a single label it
               reports, for example, a 95% probability of belonging to the hardcore-poor class.

            2. Borderline households (e.g. 45%) become visible. Zakat practice often gives such cases the
               benefit of the doubt, and LCA shows which households they are.

            **Model:** P(Y) = Σ_k π_k ∏_j P(Y_j | C_k)

            Choose the number of classes by BIC/AIC (lower is better).
            """)

        col1, col2 = st.columns([1, 2])

        with col1:
            st.markdown("#### Configuration")
            k_min, k_max = st.slider("Class Range", 2, 10, (2, 6), key="lca_range")
            max_iter = st.slider("Max EM Iterations", 50, 500, 100)
            n_init_lca = st.slider("Random Initializations", 5, 30, 10)

            run_lca = st.button("Run LCA Model Selection", type="primary", use_container_width=True)

        with col2:
            if run_lca:
                results = []
                progress = st.progress(0)
                status = st.empty()

                k_range = range(k_min, k_max + 1)

                for i, k in enumerate(k_range):
                    status.text(f"Fitting LCA with {k} classes...")
                    progress.progress((i + 1) / len(k_range))

                    try:
                        model = LatentClassModel()
                        model.set_params(n_classes=k, max_iter=max_iter, n_init=n_init_lca)
                        labels = model.fit_predict(X_array)
                        stats = model.get_model_fit_statistics()

                        results.append({
                            'Classes': k,
                            'BIC': stats['bic'],
                            'AIC': stats['aic'],
                            'Log-Likelihood': stats['log_likelihood'],
                            'Entropy': stats['entropy'],
                            'model': model,
                            'labels': labels
                        })
                    except Exception as e:
                        st.warning(f"LCA with {k} classes failed: {e}")

                progress.empty()
                status.empty()

                if results:
                    st.session_state.lca_results = results

                    results_df = pd.DataFrame([
                        {k: v for k, v in r.items() if k not in ['model', 'labels']}
                        for r in results
                    ])

                    # Find optimal
                    optimal_idx = results_df['BIC'].idxmin()
                    optimal_k = int(results_df.loc[optimal_idx, 'Classes'])

                    st.success(f"Optimal number of classes: **{optimal_k}** (minimum BIC)")

                    # Comparison table
                    st.markdown("#### Model Comparison")
                    st.dataframe(
                        results_df.style.highlight_min(subset=['BIC', 'AIC']),
                        use_container_width=True,
                        hide_index=True
                    )

                    # BIC/AIC plot
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=results_df['Classes'], y=results_df['BIC'],
                        name='BIC', mode='lines+markers'
                    ))
                    fig.add_trace(go.Scatter(
                        x=results_df['Classes'], y=results_df['AIC'],
                        name='AIC', mode='lines+markers'
                    ))
                    fig.add_vline(x=optimal_k, line_dash="dash", line_color="green",
                                  annotation_text=f"Optimal K={optimal_k}")
                    fig.update_layout(
                        title="Information Criteria by Number of Classes",
                        xaxis_title="Number of Classes",
                        yaxis_title="Information Criterion (lower = better)",
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Store best model
                    best_model = results[optimal_idx]['model']
                    best_labels = results[optimal_idx]['labels']
                    st.session_state.lca_labels = best_labels
                    st.session_state.lca_model = best_model

                    # Item response probabilities
                    st.markdown(f"#### Item Response Probabilities ({optimal_k} Classes)")
                    item_probs = best_model.get_item_response_probabilities()
                    short_cols = [get_short_name(c) for c in binary_cols]
                    item_probs_df = pd.DataFrame(
                        item_probs,
                        index=[f'Class {i}' for i in range(optimal_k)],
                        columns=short_cols
                    )

                    fig = px.imshow(
                        item_probs_df,
                        text_auto='.2f',
                        color_continuous_scale='YlOrRd',
                        aspect='auto',
                        title='P(Deprived | Class)'
                    )
                    fig.update_layout(height=350)
                    st.plotly_chart(fig, use_container_width=True)

    # -------------------------------------------------------------------------
    elif model_tab == "C. Hierarchical + MCA":
        st.subheader("Model C: Hierarchical Clustering with MCA")

        st.info("""
        **Method:**
        1. Multiple correspondence analysis (MCA) maps the binary indicators to continuous coordinates
        2. Agglomerative hierarchical clustering runs on the MCA components

        The dendrogram shows how the poverty groups nest inside each other.
        """)

        col1, col2 = st.columns([1, 2])

        with col1:
            st.markdown("#### Configuration")
            n_components = st.slider("MCA Components", 2, 10, 5)
            linkage_method = st.selectbox(
                "Linkage Method",
                ['ward', 'average', 'complete', 'single'],
                help="Ward: minimizes variance, Average: uses mean distance"
            )
            n_clusters_hac = st.slider("Number of Clusters", 2, 10, 4, key="hac_k")

            run_hac = st.button("Run HAC + MCA", type="primary", use_container_width=True)

        with col2:
            if run_hac:
                with st.spinner("Performing MCA..."):
                    mca_result = perform_mca(X_binary, binary_cols, n_components=n_components)
                    coords = mca_result['coordinates'].values

                with st.spinner("Running hierarchical clustering..."):
                    Z = linkage(coords, method=linkage_method)
                    labels = fcluster(Z, t=n_clusters_hac, criterion='maxclust') - 1

                st.session_state.hac_labels = labels

                st.success(f"HAC completed with {n_clusters_hac} clusters.")

                # MCA variance
                st.markdown("#### MCA Explained Inertia")
                inertia = mca_result['explained_inertia']
                inertia_df = pd.DataFrame({
                    'Component': [f'Dim{i+1}' for i in range(len(inertia))],
                    'Inertia': inertia,
                    'Cumulative': np.cumsum(inertia)
                })
                st.dataframe(inertia_df, use_container_width=True, hide_index=True)

                # 2D MCA scatter with clusters
                st.markdown("#### MCA Projection with Clusters")
                coords_df = mca_result['coordinates'].copy()
                coords_df['Cluster'] = [f'Cluster {l}' for l in labels]

                fig = px.scatter(
                    coords_df,
                    x='Dim1', y='Dim2',
                    color='Cluster',
                    title=f'MCA Space (Dim1: {inertia[0]:.1%}, Dim2: {inertia[1]:.1%})',
                    opacity=0.7
                )
                fig.update_layout(height=450)
                st.plotly_chart(fig, use_container_width=True)

                # Cluster sizes
                sizes = pd.Series(labels).value_counts().sort_index()
                sizes_df = pd.DataFrame({
                    'Cluster': [f'Cluster {k}' for k in sizes.index],
                    'Count': sizes.values,
                    'Proportion': (sizes.values / len(labels) * 100).round(1)
                })
                st.dataframe(sizes_df, use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------------
    elif model_tab == "D. Model Comparison":
        st.subheader("Model Comparison")

        st.info("""
        Compares the clustering solutions on internal validation metrics, using Jaccard distance for
        the binary data.
        """)

        # Check for available results
        available_models = []

        if 'kmodes_labels' in st.session_state:
            available_models.append(('K-Modes', st.session_state.kmodes_labels))
        if 'lca_labels' in st.session_state:
            available_models.append(('LCA', st.session_state.lca_labels))
        if 'hac_labels' in st.session_state:
            available_models.append(('HAC + MCA', st.session_state.hac_labels))

        if not available_models:
            st.warning("No clustering results available. Run models in previous tabs first.")
        else:
            # Compute metrics for all models
            comparison_data = []

            for name, labels in available_models:
                try:
                    sil_jaccard = silhouette_with_precomputed(X_array, labels, 'jaccard')
                    sil_euclidean = silhouette_score(X_array, labels)
                    db = davies_bouldin_score(X_array, labels)
                    ch = calinski_harabasz_score(X_array, labels)
                    n_clusters = len(np.unique(labels))

                    comparison_data.append({
                        'Model': name,
                        'K': n_clusters,
                        'Silhouette (Jaccard)': sil_jaccard,
                        'Silhouette (Euclidean)': sil_euclidean,
                        'Davies-Bouldin': db,
                        'Calinski-Harabasz': ch
                    })
                except Exception as e:
                    st.warning(f"Metrics failed for {name}: {e}")

            if comparison_data:
                comp_df = pd.DataFrame(comparison_data)

                st.markdown("#### Validation Metrics Comparison")
                st.dataframe(
                    comp_df.style
                    .highlight_max(subset=['Silhouette (Jaccard)', 'Silhouette (Euclidean)', 'Calinski-Harabasz'])
                    .highlight_min(subset=['Davies-Bouldin']),
                    use_container_width=True,
                    hide_index=True
                )

                # Visual comparison
                st.markdown("#### Visual Comparison")

                fig = make_subplots(rows=1, cols=2, subplot_titles=[
                    'Silhouette Score (higher = better)',
                    'Davies-Bouldin Index (lower = better)'
                ])

                fig.add_trace(
                    go.Bar(x=comp_df['Model'], y=comp_df['Silhouette (Jaccard)'], name='Jaccard'),
                    row=1, col=1
                )
                fig.add_trace(
                    go.Bar(x=comp_df['Model'], y=comp_df['Davies-Bouldin'], name='DB Index'),
                    row=1, col=2
                )

                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

                # Recommendation
                best_model = comp_df.loc[comp_df['Silhouette (Jaccard)'].idxmax(), 'Model']
                st.success(f"**Recommended Model:** {best_model} (highest Silhouette with Jaccard distance)")

    # -------------------------------------------------------------------------
    elif model_tab == "E. AutoML Optimizer":
        st.subheader("AutoML: Genetic Algorithm Search")

        st.info("""
        **AutoML** uses a genetic algorithm (GA) to search for a good clustering configuration. The
        model, the number of clusters and the feature subset are evolved together instead of being
        tested one by one.
        """)

        with st.expander("How the Genetic Algorithm Works", expanded=True):
            st.markdown("""
            #### Encoding

            Each individual in the population is one complete clustering configuration:

            | Gene | Description | Values |
            |------|-------------|--------|
            | **Model Type** | Which algorithm | 0 = K-Modes, 1 = LCA |
            | **K** | Number of clusters | 2-15 |
            | **Feature Mask** | Which variables to use | Binary string (e.g., `11010...`) |

            ---

            #### Zakat Effectiveness Score (ZES)

            The fitness function:

            **ZES = w1*Silhouette_Jaccard + w2*Stability + w3*Balance + w4*MaqasidSeparation**

            - **Silhouette (Jaccard):** cluster separation under Jaccard distance
            - **Stability:** agreement of the clusters across bootstrap samples
            - **Balance:** penalty for very small or dominant clusters
            - **Maqasid separation:** how far the clusters differ on the Maqasid indicators

            ---

            #### Procedure

            1. **Initialise:** create 50 random configurations
            2. **Evaluate:** compute the ZES of each
            3. **Select:** keep the top 10 (elitism)
            4. **Crossover:** combine genes from the top configurations
            5. **Mutate:** apply random changes to explore new configurations
            6. **Repeat** for 10-20 generations
            """)

        st.divider()

        # =================================================================
        # GENETIC ALGORITHM IMPLEMENTATION
        # =================================================================

        import random
        import time
        from copy import deepcopy

        class ZakatGeneticOptimizer:
            """Genetic Algorithm for optimizing Zakat clustering configurations."""

            def __init__(self, X, feature_names, maqasid_indices=None):
                self.X = X
                self.feature_names = feature_names
                self.n_features = len(feature_names)
                self.maqasid_indices = maqasid_indices or []
                self.history = []

            def _encode_chromosome(self, model_type, k, feature_mask):
                """Encode a clustering configuration as a chromosome."""
                return {
                    'model_type': model_type,  # 0 = K-Modes, 1 = LCA
                    'k': k,
                    'feature_mask': feature_mask  # List of 0/1
                }

            def _decode_chromosome(self, chrom):
                """Decode chromosome back to configuration."""
                return chrom['model_type'], chrom['k'], chrom['feature_mask']

            def _random_chromosome(self, k_min=2, k_max=10, min_features=5):
                """Generate a random chromosome."""
                model_type = random.randint(0, 1)
                k = random.randint(k_min, k_max)
                # Random feature mask with at least min_features
                feature_mask = [random.randint(0, 1) for _ in range(self.n_features)]
                while sum(feature_mask) < min_features:
                    idx = random.randint(0, self.n_features - 1)
                    feature_mask[idx] = 1
                return self._encode_chromosome(model_type, k, feature_mask)

            def _fitness(self, chrom, w1=0.35, w2=0.25, w3=0.20, w4=0.20, n_bootstrap=5):
                """Calculate Zakat Effectiveness Score (ZES)."""
                model_type, k, feature_mask = self._decode_chromosome(chrom)

                # Get selected features
                selected_idx = [i for i, m in enumerate(feature_mask) if m == 1]
                if len(selected_idx) < 3:
                    return 0.0, {}  # Invalid configuration

                X_subset = self.X[:, selected_idx]

                try:
                    # Fit model
                    if model_type == 0:  # K-Modes
                        model = KModesModel()
                        model.set_params(n_clusters=k, n_init=3)
                        labels = model.fit_predict(X_subset)
                    else:  # LCA
                        model = LatentClassModel()
                        model.set_params(n_classes=k, max_iter=50, n_init=3)
                        labels = model.fit_predict(X_subset)

                    # Component 1: Silhouette with Jaccard
                    try:
                        dist_matrix = compute_distance_matrix(X_subset, 'jaccard')
                        silhouette = silhouette_score(dist_matrix, labels, metric='precomputed')
                        silhouette = max(0, (silhouette + 1) / 2)  # Normalize to 0-1
                    except:
                        silhouette = 0.0

                    # Component 2: Stability (quick bootstrap)
                    ari_values = []
                    for _ in range(n_bootstrap):
                        boot_idx = np.random.choice(len(X_subset), size=int(0.8 * len(X_subset)), replace=True)
                        X_boot = X_subset[boot_idx]
                        try:
                            if model_type == 0:
                                boot_model = KModesModel()
                                boot_model.set_params(n_clusters=k, n_init=2)
                                boot_labels = boot_model.fit_predict(X_boot)
                            else:
                                boot_model = LatentClassModel()
                                boot_model.set_params(n_classes=k, max_iter=30, n_init=2)
                                boot_labels = boot_model.fit_predict(X_boot)
                            # Compare with original on same samples
                            orig_labels = labels[boot_idx]
                            ari = adjusted_rand_score(orig_labels, boot_labels)
                            ari_values.append(max(0, ari))
                        except:
                            pass
                    stability = np.mean(ari_values) if ari_values else 0.0

                    # Component 3: Balance (penalize imbalanced clusters)
                    cluster_sizes = np.bincount(labels)
                    min_ratio = cluster_sizes.min() / cluster_sizes.max()
                    balance = min_ratio  # Higher is better (0-1 range)

                    # Component 4: Maqasid Separation
                    maqasid_sep = 0.0
                    if self.maqasid_indices:
                        maq_selected = [i for i in range(len(selected_idx))
                                       if selected_idx[i] in self.maqasid_indices]
                        if len(maq_selected) >= 2:
                            # Measure variance in Maqasid deprivation across clusters
                            maq_rates = []
                            for cl in np.unique(labels):
                                mask = labels == cl
                                if mask.sum() > 0 and len(maq_selected) > 0:
                                    cl_maq_rate = X_subset[mask][:, maq_selected].mean()
                                    maq_rates.append(cl_maq_rate)
                            if len(maq_rates) > 1:
                                maqasid_sep = np.std(maq_rates) * 2  # Normalize
                                maqasid_sep = min(1.0, maqasid_sep)

                    # Calculate ZES
                    zes = w1 * silhouette + w2 * stability + w3 * balance + w4 * maqasid_sep

                    metrics = {
                        'silhouette': silhouette,
                        'stability': stability,
                        'balance': balance,
                        'maqasid_sep': maqasid_sep,
                        'zes': zes,
                        'n_features': len(selected_idx),
                        'model': 'K-Modes' if model_type == 0 else 'LCA',
                        'k': k,
                        'labels': labels
                    }

                    return zes, metrics

                except Exception as e:
                    return 0.0, {'error': str(e)}

            def _crossover(self, parent1, parent2):
                """Single-point crossover for chromosomes."""
                child = {}

                # Model type from random parent
                child['model_type'] = random.choice([parent1['model_type'], parent2['model_type']])

                # K: average or random parent
                if random.random() < 0.5:
                    child['k'] = (parent1['k'] + parent2['k']) // 2
                else:
                    child['k'] = random.choice([parent1['k'], parent2['k']])

                # Feature mask: crossover point
                crossover_point = random.randint(1, self.n_features - 1)
                child['feature_mask'] = (parent1['feature_mask'][:crossover_point] +
                                        parent2['feature_mask'][crossover_point:])

                return child

            def _mutate(self, chrom, mutation_rate=0.1):
                """Apply random mutations to chromosome."""
                mutated = deepcopy(chrom)

                # Mutate model type
                if random.random() < mutation_rate:
                    mutated['model_type'] = 1 - mutated['model_type']

                # Mutate K
                if random.random() < mutation_rate:
                    mutated['k'] = max(2, min(15, mutated['k'] + random.randint(-2, 2)))

                # Mutate feature mask
                for i in range(len(mutated['feature_mask'])):
                    if random.random() < mutation_rate:
                        mutated['feature_mask'][i] = 1 - mutated['feature_mask'][i]

                # Ensure minimum features
                while sum(mutated['feature_mask']) < 3:
                    idx = random.randint(0, len(mutated['feature_mask']) - 1)
                    mutated['feature_mask'][idx] = 1

                return mutated

            def evolve(self, population_size=30, n_generations=10, elite_size=5,
                      mutation_rate=0.15, k_min=2, k_max=10, progress_callback=None):
                """Run the genetic algorithm."""

                # Initialize population
                population = [self._random_chromosome(k_min, k_max)
                             for _ in range(population_size)]

                best_overall = None
                best_fitness = 0.0
                self.history = []

                for gen in range(n_generations):
                    # Evaluate fitness
                    fitness_scores = []
                    for chrom in population:
                        score, metrics = self._fitness(chrom)
                        fitness_scores.append((score, chrom, metrics))

                    # Sort by fitness
                    fitness_scores.sort(key=lambda x: x[0], reverse=True)

                    # Record best of generation
                    gen_best = fitness_scores[0]
                    self.history.append({
                        'generation': gen + 1,
                        'best_fitness': gen_best[0],
                        'avg_fitness': np.mean([f[0] for f in fitness_scores]),
                        'best_config': gen_best[2]
                    })

                    # Update overall best
                    if gen_best[0] > best_fitness:
                        best_fitness = gen_best[0]
                        best_overall = gen_best

                    # Progress callback
                    if progress_callback:
                        progress_callback(gen + 1, n_generations, gen_best[0], gen_best[2])

                    # Selection: keep elite
                    elite = [f[1] for f in fitness_scores[:elite_size]]

                    # Create new population
                    new_population = list(elite)  # Keep elite

                    # Fill rest with offspring
                    while len(new_population) < population_size:
                        parent1 = random.choice(elite)
                        parent2 = random.choice(elite)
                        child = self._crossover(parent1, parent2)
                        child = self._mutate(child, mutation_rate)
                        new_population.append(child)

                    population = new_population

                return best_overall, self.history

        # =================================================================
        # STREAMLIT UI - CONTROL ROOM
        # =================================================================

        st.markdown("### Settings")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### Population Settings")
            pop_size = st.slider("Population Size", 10, 100, 30,
                                help="Number of candidate solutions per generation")
            n_generations = st.slider("Generations", 5, 30, 10,
                                     help="Number of evolution cycles")
            elite_size = st.slider("Elite Size", 3, 15, 5,
                                  help="Top performers kept each generation")

        with col2:
            st.markdown("#### Search Space")
            k_min, k_max = st.slider("K Range", 2, 15, (2, 8),
                                    help="Range of cluster numbers to explore")
            mutation_rate = st.slider("Mutation Rate", 0.05, 0.30, 0.15,
                                     help="Probability of random gene changes")

        with col3:
            st.markdown("#### Fitness Weights")
            w_silhouette = st.slider("Silhouette Weight", 0.0, 1.0, 0.35)
            w_stability = st.slider("Stability Weight", 0.0, 1.0, 0.25)
            w_balance = st.slider("Balance Weight", 0.0, 1.0, 0.20)
            w_maqasid = st.slider("Maqasid Weight", 0.0, 1.0, 0.20)

        # Normalize weights
        total_w = w_silhouette + w_stability + w_balance + w_maqasid
        if total_w > 0:
            w_silhouette /= total_w
            w_stability /= total_w
            w_balance /= total_w
            w_maqasid /= total_w

        st.divider()

        # =================================================================
        # RUN OPTIMIZATION
        # =================================================================

        run_automl = st.button("Start Evolution", type="primary", use_container_width=True)

        if run_automl:
            st.markdown("### Live Progress")

            # Find Maqasid indices
            maqasid_cols = FEATURE_GROUPS.get('Maqasid Syariah', [])
            maqasid_indices = [i for i, col in enumerate(binary_cols) if col in maqasid_cols]

            # =================================================================
            # DETAILED PROGRESS UI LAYOUT
            # =================================================================

            # Top status bar
            status_header = st.empty()

            # Main progress
            col_prog1, col_prog2 = st.columns([3, 1])
            with col_prog1:
                progress_bar = st.progress(0)
            with col_prog2:
                time_display = st.empty()

            st.divider()

            # Two-column layout for detailed progress
            col_left, col_right = st.columns([1, 1])

            with col_left:
                st.markdown("#### Generation Details")
                gen_status = st.empty()
                st.markdown("#### Current Best Configuration")
                best_config_display = st.empty()
                st.markdown("#### Fitness Components")
                fitness_components = st.empty()

            with col_right:
                st.markdown("#### Population Evaluation Log")
                eval_log_container = st.container(height=400)
                eval_log = eval_log_container.empty()

            st.divider()

            # Bottom section - charts and top performers
            chart_col, top_col = st.columns([2, 1])

            with chart_col:
                st.markdown("#### Evolution Progress")
                chart_placeholder = st.empty()

            with top_col:
                st.markdown("#### Top 5 This Generation")
                top_performers = st.empty()

            st.divider()

            # Detailed operations log
            st.markdown("#### Genetic Operations Log")
            ops_log_container = st.container(height=200)
            ops_log = ops_log_container.empty()

            # =================================================================
            # ENHANCED OPTIMIZER WITH DETAILED CALLBACKS
            # =================================================================

            class DetailedZakatOptimizer(ZakatGeneticOptimizer):
                """Enhanced optimizer with detailed progress reporting."""

                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.eval_logs = []
                    self.ops_logs = []
                    self.generation_stats = []
                    self.start_time = None

                def evolve_detailed(self, population_size=30, n_generations=10, elite_size=5,
                                   mutation_rate=0.15, k_min=2, k_max=10,
                                   ui_callbacks=None):
                    """Run GA with detailed UI updates."""

                    self.start_time = time.time()
                    self.eval_logs = []
                    self.ops_logs = []

                    # Initialize population
                    self._log_op("INIT", f"Creating initial population of {population_size} chromosomes...")
                    population = []
                    for i in range(population_size):
                        chrom = self._random_chromosome(k_min, k_max)
                        population.append(chrom)
                        model_type = "K-Modes" if chrom['model_type'] == 0 else "LCA"
                        n_feat = sum(chrom['feature_mask'])
                        self._log_op("INIT", f"  Chromosome #{i+1}: {model_type}, K={chrom['k']}, Features={n_feat}")

                    if ui_callbacks:
                        ui_callbacks['update_ops_log'](self.ops_logs)

                    best_overall = None
                    best_fitness = 0.0
                    self.history = []

                    for gen in range(n_generations):
                        gen_start = time.time()
                        self.eval_logs = []  # Reset per generation

                        self._log_op("GEN", f"=== GENERATION {gen+1}/{n_generations} ===")

                        # Update generation status
                        if ui_callbacks:
                            elapsed = time.time() - self.start_time
                            ui_callbacks['update_status'](gen + 1, n_generations, elapsed)

                        # Evaluate fitness for each chromosome
                        self._log_op("EVAL", f"Evaluating {len(population)} chromosomes...")
                        fitness_scores = []

                        for idx, chrom in enumerate(population):
                            eval_start = time.time()
                            score, metrics = self._fitness(chrom,
                                                          w1=ui_callbacks.get('weights', {}).get('w1', 0.35),
                                                          w2=ui_callbacks.get('weights', {}).get('w2', 0.25),
                                                          w3=ui_callbacks.get('weights', {}).get('w3', 0.20),
                                                          w4=ui_callbacks.get('weights', {}).get('w4', 0.20))
                            eval_time = time.time() - eval_start

                            model_type = "K-Modes" if chrom['model_type'] == 0 else "LCA"
                            n_feat = sum(chrom['feature_mask'])

                            # Detailed eval log entry
                            log_entry = {
                                'idx': idx + 1,
                                'model': model_type,
                                'k': chrom['k'],
                                'features': n_feat,
                                'zes': score,
                                'sil': metrics.get('silhouette', 0),
                                'stab': metrics.get('stability', 0),
                                'bal': metrics.get('balance', 0),
                                'maq': metrics.get('maqasid_sep', 0),
                                'time': eval_time
                            }
                            self.eval_logs.append(log_entry)
                            fitness_scores.append((score, chrom, metrics))

                            # Update UI every 3 evaluations or on last one
                            if ui_callbacks and (idx % 3 == 0 or idx == len(population) - 1):
                                ui_callbacks['update_eval_log'](self.eval_logs, idx + 1, len(population))
                                # Update progress within generation
                                gen_progress = (gen + (idx + 1) / len(population)) / n_generations
                                ui_callbacks['update_progress'](gen_progress)

                        # Sort by fitness
                        fitness_scores.sort(key=lambda x: x[0], reverse=True)

                        # Generation statistics
                        gen_fitness = [f[0] for f in fitness_scores]
                        gen_stats = {
                            'gen': gen + 1,
                            'best': max(gen_fitness),
                            'worst': min(gen_fitness),
                            'avg': np.mean(gen_fitness),
                            'std': np.std(gen_fitness),
                            'time': time.time() - gen_start
                        }
                        self.generation_stats.append(gen_stats)

                        self._log_op("STATS", f"Gen {gen+1} Stats: Best={gen_stats['best']:.4f}, Avg={gen_stats['avg']:.4f}, Worst={gen_stats['worst']:.4f}")

                        # Record best of generation
                        gen_best = fitness_scores[0]
                        self.history.append({
                            'generation': gen + 1,
                            'best_fitness': gen_best[0],
                            'avg_fitness': gen_stats['avg'],
                            'std_fitness': gen_stats['std'],
                            'best_config': gen_best[2]
                        })

                        # Update overall best
                        if gen_best[0] > best_fitness:
                            best_fitness = gen_best[0]
                            best_overall = gen_best
                            self._log_op("BEST", f"NEW BEST FOUND! ZES={best_fitness:.4f}")

                        # Update UI with generation results
                        if ui_callbacks:
                            ui_callbacks['update_gen_complete'](
                                gen + 1, gen_stats, gen_best,
                                fitness_scores[:5], self.history
                            )

                        # SELECTION
                        self._log_op("SELECT", f"Selecting top {elite_size} elite chromosomes...")
                        elite = []
                        for i, (score, chrom, metrics) in enumerate(fitness_scores[:elite_size]):
                            elite.append(chrom)
                            model_type = "K-Modes" if chrom['model_type'] == 0 else "LCA"
                            self._log_op("SELECT", f"  Elite #{i+1}: {model_type}, K={chrom['k']}, ZES={score:.4f}")

                        # Create new population
                        new_population = list(elite)  # Keep elite

                        # CROSSOVER & MUTATION
                        self._log_op("BREED", f"Creating {population_size - elite_size} offspring...")
                        offspring_count = 0

                        while len(new_population) < population_size:
                            # Select parents
                            p1_idx = random.randint(0, elite_size - 1)
                            p2_idx = random.randint(0, elite_size - 1)
                            parent1 = elite[p1_idx]
                            parent2 = elite[p2_idx]

                            # Crossover
                            child = self._crossover(parent1, parent2)
                            p1_model = "KM" if parent1['model_type'] == 0 else "LCA"
                            p2_model = "KM" if parent2['model_type'] == 0 else "LCA"
                            c_model = "KM" if child['model_type'] == 0 else "LCA"

                            crossover_log = f"  P1({p1_model},K={parent1['k']}) x P2({p2_model},K={parent2['k']}) -> Child({c_model},K={child['k']})"

                            # Mutation
                            old_model = child['model_type']
                            old_k = child['k']
                            old_feat = sum(child['feature_mask'])

                            child = self._mutate(child, mutation_rate)

                            new_model = child['model_type']
                            new_k = child['k']
                            new_feat = sum(child['feature_mask'])

                            mutations = []
                            if old_model != new_model:
                                mutations.append(f"Model: {'KM' if old_model == 0 else 'LCA'}->{'KM' if new_model == 0 else 'LCA'}")
                            if old_k != new_k:
                                mutations.append(f"K: {old_k}->{new_k}")
                            if old_feat != new_feat:
                                mutations.append(f"Feat: {old_feat}->{new_feat}")

                            if mutations:
                                self._log_op("MUTATE", crossover_log + f" | Mutations: {', '.join(mutations)}")
                            else:
                                self._log_op("CROSS", crossover_log)

                            new_population.append(child)
                            offspring_count += 1

                        population = new_population

                        # Update ops log
                        if ui_callbacks:
                            ui_callbacks['update_ops_log'](self.ops_logs[-20:])  # Keep last 20

                    return best_overall, self.history

                def _log_op(self, op_type, message):
                    """Log a genetic operation."""
                    timestamp = time.time() - self.start_time if self.start_time else 0
                    self.ops_logs.append({
                        'time': timestamp,
                        'type': op_type,
                        'message': message
                    })

            # =================================================================
            # UI UPDATE FUNCTIONS
            # =================================================================

            gen_history = []
            fitness_history = []
            avg_fitness_history = []

            def update_status(gen, total, elapsed):
                mins = int(elapsed // 60)
                secs = int(elapsed % 60)
                status_header.markdown(f"""
                ### Generation {gen} / {total}
                """)
                time_display.markdown(f"**Elapsed:** {mins}m {secs}s")

            def update_progress(progress):
                progress_bar.progress(min(progress, 1.0))

            def update_eval_log(logs, current, total):
                # Create a formatted table of evaluations
                if logs:
                    log_text = f"**Evaluating: {current}/{total}**\n\n"
                    log_text += "| # | Model | K | Feat | ZES | Sil | Stab | Bal | Maq | Time |\n"
                    log_text += "|---|-------|---|------|-----|-----|------|-----|-----|------|\n"

                    # Show last 12 entries
                    for entry in logs[-12:]:
                        log_text += f"| {entry['idx']} | {entry['model']} | {entry['k']} | {entry['features']} | "
                        log_text += f"**{entry['zes']:.3f}** | {entry['sil']:.2f} | {entry['stab']:.2f} | "
                        log_text += f"{entry['bal']:.2f} | {entry['maq']:.2f} | {entry['time']:.1f}s |\n"

                    eval_log.markdown(log_text)

            def update_gen_complete(gen, stats, best, top5, history):
                # Update generation status
                gen_status.markdown(f"""
                | Metric | Value |
                |--------|-------|
                | **Generation** | {gen} |
                | **Best ZES** | {stats['best']:.4f} |
                | **Average ZES** | {stats['avg']:.4f} |
                | **Std Dev** | {stats['std']:.4f} |
                | **Worst ZES** | {stats['worst']:.4f} |
                | **Gen Time** | {stats['time']:.1f}s |
                """)

                # Update best config display
                best_metrics = best[2]
                best_chrom = best[1]
                selected_feat_names = [get_short_name(binary_cols[i])
                                      for i, m in enumerate(best_chrom['feature_mask']) if m == 1]

                best_config_display.markdown(f"""
                **Model:** {best_metrics.get('model', 'N/A')}
                **Clusters (K):** {best_metrics.get('k', 'N/A')}
                **Features:** {best_metrics.get('n_features', 'N/A')}/{len(binary_cols)}

                **Selected Features:**
                {', '.join(selected_feat_names[:8])}{'...' if len(selected_feat_names) > 8 else ''}
                """)

                # Update fitness components
                fitness_components.markdown(f"""
                | Component | Score | Weight | Contribution |
                |-----------|-------|--------|--------------|
                | Silhouette | {best_metrics.get('silhouette', 0):.3f} | {w_silhouette:.2f} | {best_metrics.get('silhouette', 0) * w_silhouette:.3f} |
                | Stability | {best_metrics.get('stability', 0):.3f} | {w_stability:.2f} | {best_metrics.get('stability', 0) * w_stability:.3f} |
                | Balance | {best_metrics.get('balance', 0):.3f} | {w_balance:.2f} | {best_metrics.get('balance', 0) * w_balance:.3f} |
                | Maqasid Sep. | {best_metrics.get('maqasid_sep', 0):.3f} | {w_maqasid:.2f} | {best_metrics.get('maqasid_sep', 0) * w_maqasid:.3f} |
                | **TOTAL ZES** | | | **{best_metrics.get('zes', 0):.4f}** |
                """)

                # Update top 5 performers
                top5_text = ""
                for i, (score, chrom, metrics) in enumerate(top5):
                    model = "K-Modes" if chrom['model_type'] == 0 else "LCA"
                    medal = ["1st", "2nd", "3rd", "4th", "5th"][i]
                    top5_text += f"**{medal}:** {model}, K={chrom['k']}, F={sum(chrom['feature_mask'])}, ZES={score:.4f}\n\n"
                top_performers.markdown(top5_text)

                # Update chart
                gen_history.append(gen)
                fitness_history.append(stats['best'])
                avg_fitness_history.append(stats['avg'])

                if len(gen_history) > 1:
                    chart_df = pd.DataFrame({
                        'Generation': gen_history + gen_history,
                        'ZES': fitness_history + avg_fitness_history,
                        'Type': ['Best'] * len(gen_history) + ['Average'] * len(gen_history)
                    })
                    fig = px.line(chart_df, x='Generation', y='ZES', color='Type',
                                 title='Fitness Evolution',
                                 markers=True)
                    fig.update_layout(height=300)
                    chart_placeholder.plotly_chart(fig, use_container_width=True)

            def update_ops_log(logs):
                if logs:
                    log_text = ""
                    for entry in logs[-15:]:
                        time_str = f"{entry['time']:.1f}s"
                        type_icon = {
                            'INIT': '[INIT]',
                            'GEN': '[GEN]',
                            'EVAL': '[EVAL]',
                            'STATS': '[STATS]',
                            'BEST': '[BEST]',
                            'SELECT': '[SELECT]',
                            'BREED': '[BREED]',
                            'CROSS': '[CROSS]',
                            'MUTATE': '[MUTATE]'
                        }.get(entry['type'], '[???]')
                        log_text += f"`{time_str}` **{type_icon}** {entry['message']}\n\n"
                    ops_log.markdown(log_text)

            # =================================================================
            # RUN THE OPTIMIZER
            # =================================================================

            optimizer = DetailedZakatOptimizer(
                X_array,
                binary_cols,
                maqasid_indices=maqasid_indices
            )

            ui_callbacks = {
                'update_status': update_status,
                'update_progress': update_progress,
                'update_eval_log': update_eval_log,
                'update_gen_complete': update_gen_complete,
                'update_ops_log': update_ops_log,
                'weights': {
                    'w1': w_silhouette,
                    'w2': w_stability,
                    'w3': w_balance,
                    'w4': w_maqasid
                }
            }

            best_result, history = optimizer.evolve_detailed(
                population_size=pop_size,
                n_generations=n_generations,
                elite_size=elite_size,
                mutation_rate=mutation_rate,
                k_min=k_min,
                k_max=k_max,
                ui_callbacks=ui_callbacks
            )

            progress_bar.progress(1.0)
            status_header.success("### Evolution complete")

            # =================================================================
            # RESULTS PANEL
            # =================================================================

            st.divider()
            st.markdown("### Best Configuration Found")

            if best_result and best_result[2]:
                best_metrics = best_result[2]
                best_chrom = best_result[1]

                col1, col2 = st.columns([1, 2])

                with col1:
                    st.markdown("#### Best Configuration")
                    st.metric("Zakat Effectiveness Score", f"{best_metrics.get('zes', 0):.4f}")
                    st.markdown(f"""
                    - **Model:** {best_metrics.get('model', 'N/A')}
                    - **K (Clusters):** {best_metrics.get('k', 'N/A')}
                    - **Features Used:** {best_metrics.get('n_features', 'N/A')} / {len(binary_cols)}
                    """)

                    # Show selected features
                    st.markdown("#### Selected Features")
                    selected_features = [binary_cols[i] for i, m in enumerate(best_chrom['feature_mask']) if m == 1]
                    for feat in selected_features:
                        st.write(f"- {get_short_name(feat)}")

                with col2:
                    st.markdown("#### Component Scores")

                    scores_df = pd.DataFrame({
                        'Component': ['Silhouette (Jaccard)', 'Stability (ARI)', 'Balance', 'Maqasid Separation'],
                        'Score': [
                            best_metrics.get('silhouette', 0),
                            best_metrics.get('stability', 0),
                            best_metrics.get('balance', 0),
                            best_metrics.get('maqasid_sep', 0)
                        ],
                        'Weight': [w_silhouette, w_stability, w_balance, w_maqasid],
                        'Contribution': [
                            best_metrics.get('silhouette', 0) * w_silhouette,
                            best_metrics.get('stability', 0) * w_stability,
                            best_metrics.get('balance', 0) * w_balance,
                            best_metrics.get('maqasid_sep', 0) * w_maqasid
                        ]
                    })

                    fig = px.bar(scores_df, x='Component', y='Score',
                                title='Fitness Component Breakdown',
                                color='Score', color_continuous_scale='Greens')
                    fig.update_layout(height=350)
                    st.plotly_chart(fig, use_container_width=True)

                # Evolution history
                st.markdown("#### Evolution History")

                history_df = pd.DataFrame(history)
                fig = px.line(history_df, x='generation', y='best_fitness',
                             title='Best Fitness by Generation',
                             markers=True,
                             labels={'generation': 'Generation', 'best_fitness': 'Best ZES'})
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)

                # Store best labels for use in validation
                if 'labels' in best_metrics:
                    st.session_state.automl_labels = best_metrics['labels']
                    st.session_state.automl_config = {
                        'model': best_metrics.get('model'),
                        'k': best_metrics.get('k'),
                        'features': selected_features,
                        'zes': best_metrics.get('zes')
                    }

                    # Cluster distribution
                    st.markdown("#### Cluster Distribution")
                    labels = best_metrics['labels']
                    sizes = pd.Series(labels).value_counts().sort_index()
                    sizes_df = pd.DataFrame({
                        'Cluster': [f'Cluster {k}' for k in sizes.index],
                        'Count': sizes.values,
                        'Proportion': (sizes.values / len(labels) * 100).round(1)
                    })
                    st.dataframe(sizes_df, use_container_width=True, hide_index=True)

                    # Quick profile heatmap
                    st.markdown("#### Quick Cluster Profile")

                    # Get data for selected features only
                    selected_idx = [i for i, m in enumerate(best_chrom['feature_mask']) if m == 1]
                    X_selected = X_array[:, selected_idx]
                    selected_short = [get_short_name(binary_cols[i]) for i in selected_idx]

                    # Calculate item response probabilities
                    n_clusters = len(np.unique(labels))
                    irp_data = []
                    for cl in range(n_clusters):
                        mask = labels == cl
                        irp_data.append(X_selected[mask].mean(axis=0))

                    irp_df = pd.DataFrame(
                        irp_data,
                        index=[f'Cluster {i}' for i in range(n_clusters)],
                        columns=selected_short
                    )

                    fig = px.imshow(
                        irp_df,
                        text_auto='.2f',
                        color_continuous_scale='YlOrRd',
                        aspect='auto',
                        title='Item Response Probabilities (Optimized Configuration)'
                    )
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)

                    st.success("""
                    **Results saved.** Continue to Phase 4 (Validation) to check this solution with bootstrap
                    stability and Maqasid profiling.
                    """)
            else:
                st.error("Evolution did not find a valid solution. Try adjusting parameters.")

# =============================================================================
# PHASE 4: VALIDATION
# =============================================================================
elif phase == "Phase 4: Validation":
    st.title("Phase 4: Validation and Maqasid Profiling")
    st.caption("Checking cluster stability and validity before the results inform zakat distribution")

    # Get binary data
    binary_cols = [col for col in ALL_INDICATORS if col in df.columns]
    X_binary = binarize_dataframe(df, binary_cols)
    X_array = X_binary.values.astype(float)

    st.info("""
    The dataset includes **Maqasid Syariah** indicators:
    *Pemeliharaan Agama* (religion), *Nyawa* (life), *Akal* (intellect),
    *Keturunan* (lineage), *Harta* (property).

    This phase checks the clusters and relates each one to a suitable form of zakat assistance.
    """)

    with st.expander("Why Maqasid Profiling Matters", expanded=False):
        st.markdown("""
        **Profiling procedure**

        1. **Interpret each cluster**, starting with cluster 1.
        2. **Maqasid check:** is cluster 1 mainly deprived on *Nyawa* (life/health) and *Harta* (wealth)?
           - **Zakat action:** immediate cash (*wang zakat*) and medical aid.

        3. **Maqasid check:** is cluster 2 mainly deprived on *Akal* (intellect/education) and *Keturunan* (lineage/social)?
           - **Zakat action:** cash alone will not solve this in the long term; *bantuan pendidikan* (scholarships) or vocational training fits better.

        ---

        **Rationale**

        Giving everyone cash ignores this distinction and works against a stated aim of zakat: moving
        recipients from *mustahiq* (receiver) to *muzakki* (payer). Clustering on the type of deprivation
        lets the intervention match the need.
        """)

    # Select model for validation
    available_models = {}
    if 'kmodes_labels' in st.session_state:
        available_models['K-Modes'] = st.session_state.kmodes_labels
    if 'lca_labels' in st.session_state:
        available_models['LCA'] = st.session_state.lca_labels
    if 'hac_labels' in st.session_state:
        available_models['HAC + MCA'] = st.session_state.hac_labels
    if 'automl_labels' in st.session_state:
        config = st.session_state.get('automl_config', {})
        model_name = f"AutoML ({config.get('model', 'Optimized')}, K={config.get('k', '?')})"
        available_models[model_name] = st.session_state.automl_labels

    if not available_models:
        st.warning("No clustering results available. Run models in Phase 3 first.")
        st.stop()

    selected_model = st.selectbox("Select Model for Validation", list(available_models.keys()))
    labels = available_models[selected_model]

    validation_tab = st.radio(
        "Validation Type",
        ["Bootstrap Stability", "External Validation", "Cluster Profiles"],
        horizontal=True,
        label_visibility="collapsed"
    )

    # -------------------------------------------------------------------------
    if validation_tab == "Bootstrap Stability":
        st.subheader("Bootstrap Stability Analysis")

        st.info("""
        **Method:**

        1. Resample households with replacement (bootstrap)
        2. Re-cluster each bootstrap sample
        3. Compare with the original labels using the adjusted Rand index (ARI)

        **Reading the mean ARI:**
        - above 0.9: very stable
        - 0.7 to 0.9: stable
        - 0.5 to 0.7: moderately stable
        - below 0.5: unstable
        """)

        col1, col2 = st.columns([1, 2])

        with col1:
            n_bootstrap = st.slider("Bootstrap Iterations", 20, 200, 50)
            sample_ratio = st.slider("Sample Ratio", 0.5, 0.95, 0.8, 0.05)

            run_stability = st.button("Run Stability Analysis", type="primary", use_container_width=True)

        with col2:
            if run_stability:
                with st.spinner(f"Running {n_bootstrap} bootstrap iterations..."):
                    # Use K-Modes for stability test
                    n_clusters = len(np.unique(labels))

                    def clustering_func(X):
                        model = KModesModel()
                        model.set_params(n_clusters=n_clusters, n_init=5)
                        return model.fit_predict(X)

                    stability = bootstrap_stability_analysis(
                        X_array,
                        clustering_func,
                        n_bootstrap=n_bootstrap,
                        sample_ratio=sample_ratio
                    )

                # Results
                st.markdown("#### Stability Results")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Mean ARI", f"{stability['mean_ari']:.3f}")
                m2.metric("Std ARI", f"{stability['std_ari']:.3f}")
                m3.metric("Grade", stability['stability_grade'])
                m4.metric("Stable?", "Yes" if stability['is_stable'] else "No")

                # Distribution plot
                if stability['ari_values']:
                    fig = px.histogram(
                        x=stability['ari_values'],
                        nbins=20,
                        title='Distribution of Bootstrap ARI Values',
                        labels={'x': 'Adjusted Rand Index', 'y': 'Count'}
                    )
                    fig.add_vline(x=0.7, line_dash="dash", line_color="green",
                                  annotation_text="Good (0.7)")
                    fig.add_vline(x=stability['mean_ari'], line_dash="solid", line_color="red",
                                  annotation_text=f"Mean ({stability['mean_ari']:.3f})")
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)

                if stability['is_stable']:
                    st.success("Clusters are **stable** across bootstrap samples.")
                else:
                    st.warning("Clusters may be **unstable**. Try a different K or method.")

    # -------------------------------------------------------------------------
    elif validation_tab == "External Validation":
        st.subheader("External Validation (Cramér's V)")

        st.info("""
        **Method:** cross-tabulate the clusters with an external categorical variable (e.g. urban/rural stratum).

        - **Chi-square:** whether the association is statistically significant
        - **Cramér's V:** strength of the association (0.1 small, 0.3 medium, 0.5 large)
        - **NMI:** normalized mutual information between the two labelings, from 0 to 1
        """)

        # Find categorical columns
        cat_columns = [col for col in df.columns if df[col].dtype == 'object' or df[col].nunique() < 10]

        external_var = st.selectbox("External Variable", cat_columns)

        if st.button("Run External Validation", type="primary"):
            with st.spinner("Computing external validation..."):
                ext_val = external_validation(labels, df[external_var].values, external_var)

            # Metrics
            st.markdown("#### Results")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Chi-Square", f"{ext_val['chi_square']:.2f}")
            m2.metric("P-Value", f"{ext_val['p_value']:.4f}")
            m3.metric("Cramer's V", f"{ext_val['cramers_v']:.3f}")
            m4.metric("NMI", f"{ext_val['nmi']:.3f}")

            # Interpretation
            if ext_val['p_value'] < 0.05:
                if ext_val['cramers_v'] > 0.5:
                    effect = "Strong"
                elif ext_val['cramers_v'] > 0.3:
                    effect = "Medium"
                else:
                    effect = "Small"
                st.success(f"**Significant association** with {effect.lower()} effect size.")
            else:
                st.warning("No significant association found.")

            # Crosstab
            st.markdown("#### Cross-tabulation (Row %)")
            st.dataframe(ext_val['crosstab_pct'], use_container_width=True)

            # Visualization
            ct_pct = ext_val['crosstab_pct']
            fig = px.bar(
                ct_pct.reset_index().melt(id_vars='Cluster', var_name='variable'),
                x='Cluster',
                y='value',
                color='variable',
                barmode='group',
                title=f'Distribution of {external_var} by Cluster',
                labels={'value': 'Percentage (%)', 'variable': external_var}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    # -------------------------------------------------------------------------
    elif validation_tab == "Cluster Profiles":
        st.subheader("Cluster Profiles and Suggested Zakat Interventions")

        st.info("""
        **Item response probabilities** give P(deprived | cluster).
        **Relative risk ratios** compare each cluster's deprivation rate with the sample average.

        The Maqasid Syariah domains then suggest a zakat intervention for each cluster.
        """)

        with st.expander("Expected Poverty Archetypes and Interventions", expanded=False):
            st.markdown("""
            | Archetype | Maqasid Deficit | Recommended Zakat Intervention |
            |-----------|-----------------|--------------------------------|
            | **Deeply Deprived** | All Maqasid | Immediate cash (*Wang Zakat*) + support across domains |
            | **Infrastructure Poor** | *Nyawa* (Life), *Harta* (Wealth) | Housing assistance, utilities support |
            | **Digital Excluded** | *Akal* (Intellect) | ICT training, device provision |
            | **Education Deficit** | *Akal* (Intellect), *Keturunan* (Lineage) | *Bantuan Pendidikan* (Scholarships), vocational training |
            | **Near Average** | Minimal | Preventive support, monitoring |
            """)

        st.markdown("""
        **Reading the heatmaps below:**
        - **Red/orange cells:** high deprivation probability (candidate for intervention)
        - **White/light cells:** low deprivation probability

        Expected archetypes:
        1. **Deeply Deprived**: high on all indicators
        2. **Infrastructure Poor**: high on services, low on income
        3. **Digital Excluded**: high only on the technology indicators
        4. **Near Average**: close to the sample average
        """)

        # Calculate profiles
        with st.spinner("Generating cluster profiles..."):
            short_cols = [get_short_name(c) for c in binary_cols]
            irp = calculate_item_response_probabilities(X_array, labels, short_cols)
            rr = calculate_relative_risk_ratios(X_array, labels, short_cols)
            profiles = generate_cluster_profiles(X_array, labels, short_cols)

        # Item Response Probabilities
        st.markdown("#### Item Response Probabilities")

        fig = px.imshow(
            irp,
            text_auto='.2f',
            color_continuous_scale='YlOrRd',
            aspect='auto',
            title='P(Deprived | Cluster)'
        )
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

        # Relative Risk Ratios
        st.markdown("#### Relative Risk Ratios")

        fig = px.imshow(
            rr,
            text_auto='.2f',
            color_continuous_scale='RdBu_r',
            color_continuous_midpoint=1.0,
            aspect='auto',
            title='RR = P(Deprived | Cluster) / P(Deprived | Population)'
        )
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

        # Cluster descriptions
        st.markdown("#### Cluster Archetypes")

        for cluster, desc in profiles['cluster_descriptions'].items():
            with st.expander(f"{cluster}", expanded=True):
                st.write(desc)

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**High Risk Indicators**")
                    high = profiles['high_risk_features'].get(cluster, {})
                    if high:
                        for feat, val in list(high.items())[:5]:
                            st.write(f"- {feat}: RR = {val:.2f}")
                    else:
                        st.write("None identified")

                with col2:
                    st.markdown("**Protected Indicators**")
                    low = profiles['low_risk_features'].get(cluster, {})
                    if low:
                        for feat, val in list(low.items())[:5]:
                            st.write(f"- {feat}: RR = {val:.2f}")
                    else:
                        st.write("None identified")

# =============================================================================
# FINAL REPORT
# =============================================================================
elif phase == "Final Report":
    st.title("Final Analysis Report")
    st.caption("Summary of the MPI clustering analysis")

    # Get binary data
    binary_cols = [col for col in ALL_INDICATORS if col in df.columns]
    X_binary = binarize_dataframe(df, binary_cols)
    X_array = X_binary.values.astype(float)

    st.markdown("---")

    # Data Summary
    st.header("1. Data Summary")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Observations", len(df))
    col2.metric("Indicators", len(binary_cols))
    col3.metric("Feature Groups", len(FEATURE_GROUPS))
    col4.metric("Mean Deprivation Rate", f"{X_binary.mean().mean():.1%}")

    # Model Results
    st.header("2. Clustering Results")

    available_models = {}
    if 'kmodes_labels' in st.session_state:
        available_models['K-Modes'] = st.session_state.kmodes_labels
    if 'lca_labels' in st.session_state:
        available_models['LCA'] = st.session_state.lca_labels
    if 'hac_labels' in st.session_state:
        available_models['HAC + MCA'] = st.session_state.hac_labels
    if 'automl_labels' in st.session_state:
        config = st.session_state.get('automl_config', {})
        model_name = f"AutoML ({config.get('model', 'Optimized')}, K={config.get('k', '?')})"
        available_models[model_name] = st.session_state.automl_labels

    if available_models:
        # Metrics comparison
        comparison_data = []

        for name, labels in available_models.items():
            try:
                sil = silhouette_with_precomputed(X_array, labels, 'jaccard')
                db = davies_bouldin_score(X_array, labels)
                n_k = len(np.unique(labels))

                comparison_data.append({
                    'Model': name,
                    'K': n_k,
                    'Silhouette (Jaccard)': round(sil, 4),
                    'Davies-Bouldin': round(db, 4)
                })
            except:
                pass

        if comparison_data:
            comp_df = pd.DataFrame(comparison_data)
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            # Determine best model
            best_idx = comp_df['Silhouette (Jaccard)'].idxmax()
            best_model = comp_df.loc[best_idx, 'Model']
            best_labels = available_models[best_model]

            st.success(f"**Recommended Solution:** {best_model}")

            # Final cluster profiles
            st.header("3. Final Cluster Profiles")

            short_cols = [get_short_name(c) for c in binary_cols]
            profiles = generate_cluster_profiles(X_array, best_labels, short_cols)

            # Cluster sizes
            sizes_df = pd.DataFrame({
                'Cluster': list(profiles['cluster_sizes'].keys()),
                'N': list(profiles['cluster_sizes'].values()),
                'Proportion': [f"{v:.1%}" for v in profiles['cluster_proportions'].values()]
            })
            st.dataframe(sizes_df, use_container_width=True, hide_index=True)

            # Heatmap
            irp = profiles['item_response_probs']

            fig = px.imshow(
                irp,
                text_auto='.2f',
                color_continuous_scale='YlOrRd',
                aspect='auto',
                title='Final Item Response Probability Heatmap'
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)

            # Descriptions
            st.header("4. Poverty Archetypes")

            for cluster, desc in profiles['cluster_descriptions'].items():
                st.markdown(f"**{cluster}:** {desc}")

            # Export options
            st.header("5. Export Results")

            col1, col2, col3 = st.columns(3)

            with col1:
                # Export labels
                export_df = df.copy()
                export_df['Cluster'] = best_labels
                st.download_button(
                    "Download Data with Clusters",
                    export_df.to_csv(index=False).encode('utf-8'),
                    "cluster_assignments.csv",
                    "text/csv"
                )

            with col2:
                # Export item response probabilities
                st.download_button(
                    "Download Item Response Probabilities",
                    irp.to_csv().encode('utf-8'),
                    "item_response_probabilities.csv",
                    "text/csv"
                )

            with col3:
                # Export relative risk ratios
                rr = profiles['relative_risks']
                st.download_button(
                    "Download Relative Risk Ratios",
                    rr.to_csv().encode('utf-8'),
                    "relative_risk_ratios.csv",
                    "text/csv"
                )
    else:
        st.warning("No clustering results available. Complete Phase 3 first.")

    # Methodology Notes
    st.header("6. Methodology Notes")

    st.markdown("""
    **Main methodological choices:**

    1. **Distance metric:** Jaccard distance for all binary data, because deprivation indicators
       are asymmetric (a shared 1 says more than a shared 0).

    2. **Correlation:** tetrachoric rather than Pearson correlation, because the indicators are binary.

    3. **Model selection:** BIC/AIC for LCA; silhouette with Jaccard distance for the
       distance-based methods.

    4. **Validation:** bootstrap stability (mean ARI above 0.7) and external validation against
       demographic variables.

    **Limitations:**

    - Results depend on the chosen number of clusters
    - Bootstrap stability can vary with the random seed
    - External validation needs a relevant demographic variable

    **References:**

    - Alkire, S. & Foster, J. (2011). Counting and Multidimensional Poverty Measurement
    - Vermunt, J.K. & Magidson, J. (2002). Latent Class Cluster Analysis
    - Huang, Z. (1998). Extensions to the K-Means Algorithm for Clustering Large Data Sets
    """)

# =============================================================================
# FOOTER
# =============================================================================
st.sidebar.divider()
st.sidebar.caption("MPI Clustering Analysis v1.0")
st.sidebar.caption("ZE-Workbench")
