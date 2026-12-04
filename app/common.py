"""Data loading, cached analysis calls and the context shared by the tabs.

Model fits, K scans, method comparisons and bootstrap runs are cached on disk,
keyed by the data and the settings, so repeating a run is instant.
"""

import hashlib
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyreadstat
import streamlit as st

from zakat_mpi.clustering import (ClusterFit, METHODS, clusterer, compare_methods,
                                  fit_clustering, resolve_options, scan_k)
from zakat_mpi.config import MPI_SURVEY_FILE
from zakat_mpi.features import drop_redundant, perform_mca, tetrachoric_correlation_matrix
from zakat_mpi.indicators import name_class
from zakat_mpi.profiling import (calculate_item_response_probabilities,
                                 calculate_relative_risk_ratios, flag_elevated)
from zakat_mpi.validation import bootstrap_stability_analysis

K_VALUES = list(range(2, 9))
REDUNDANCY_THRESHOLD = 0.9
BORDERLINE = 0.8  # LCA membership probability below which a household counts as borderline
RR_HIGH = 1.5     # relative risk at or above which an indicator marks a class...
MIN_DEPRIVED = 5  # ...provided at least this many of the class's households are deprived on it

# The options each method reads (see zakat_mpi.clustering.DEFAULT_OPTIONS).
METHOD_OPTIONS = {
    "lca": (),
    "kmodes": ("kmodes_init",),
    "hac_jaccard": ("hac_linkage",),
    "hac_mca": ("mca_components", "mca_linkage"),
}


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load_survey() -> Tuple[pd.DataFrame, object]:
    df, meta = pyreadstat.read_sav(str(MPI_SURVEY_FILE))
    return df, meta


def editor_key() -> str:
    """Key of the data table widget; a new key discards all edits."""
    return f"editor_{st.session_state.get('editor_version', 0)}"


def discard_edits() -> None:
    st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1


def edited_cells() -> Dict:
    return st.session_state.get(editor_key(), {}).get("edited_rows", {})


def working_data(original: pd.DataFrame) -> pd.DataFrame:
    """The survey with any cell edits made in the data table applied."""
    edits = edited_cells()
    if not edits:
        return original
    df = original.copy()
    for row, changes in edits.items():
        for col, value in changes.items():
            df.iat[int(row), df.columns.get_loc(col)] = value
    return df


def binary_matrix(df: pd.DataFrame, cols: List[str]) -> np.ndarray:
    return (df[cols].fillna(0).astype(float) > 0).astype(int).values


def fingerprint(*parts) -> str:
    h = hashlib.md5()
    for p in parts:
        h.update(p.tobytes() if isinstance(p, np.ndarray) else repr(p).encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- cached analysis
@st.cache_data(persist="disk", show_spinner=False)
def cached_fit(X: np.ndarray, method: str, k: int, options: Tuple) -> ClusterFit:
    start = time.time()
    fit = fit_clustering(X, method, k, dict(options))
    fit.stats["seconds"] = time.time() - start
    return fit


def fit_cached(X: np.ndarray, method: str, k: int, options: Optional[Dict] = None) -> ClusterFit:
    """One fit through the disk cache, keyed only by the options this method reads."""
    return cached_fit(X, method, k, method_options(method, resolve_options(options)))


def scan(X: np.ndarray, method: str, options: Dict,
         progress: Optional[Callable[[int, int], None]] = None) -> pd.DataFrame:
    """Fit statistics for K = 2 to 8. Each fit is cached on its own, so an interrupted scan keeps its progress."""
    def fit(X_, method_, k, options_):
        if progress:
            progress(K_VALUES.index(k), k)
        return fit_cached(X_, method_, k, options_)
    return scan_k(X, method, K_VALUES, options, fit=fit)


def compare(X: np.ndarray, k: int, options: Dict,
            progress: Optional[Callable[[int, str], None]] = None):
    """The four methods at K, from cached fits: (metrics table, adjusted Rand index between methods)."""
    def fit(X_, method_, k_, options_):
        if progress:
            progress(list(METHODS).index(method_), method_)
        return fit_cached(X_, method_, k_, options_)
    return compare_methods(X, k, options, fit=fit)


# Part of the stability cache key, so results from an earlier resampling scheme are not reused.
RESAMPLING = "80% subsamples without replacement"


@st.cache_data(persist="disk", show_spinner=False)
def cached_bootstrap(X: np.ndarray, method: str, k: int, options: Tuple, n_bootstrap: int,
                     resampling: str = RESAMPLING) -> Dict:
    return bootstrap_stability_analysis(X, clusterer(method, k, dict(options)), n_bootstrap=n_bootstrap)


@st.cache_data(show_spinner=False)
def cached_tetrachoric(frame: pd.DataFrame) -> pd.DataFrame:
    return tetrachoric_correlation_matrix(frame, list(frame.columns))


@st.cache_data(show_spinner=False)
def cached_mca(frame: pd.DataFrame, n_components: int = 5) -> Dict:
    return perform_mca(frame, list(frame.columns), n_components=n_components)


# ---------------------------------------------------------------- runs started by a button
def has_run(key: str) -> bool:
    return key in st.session_state.setdefault("runs", set())


def mark_run(key: str) -> None:
    st.session_state.setdefault("runs", set()).add(key)


# ---------------------------------------------------------------- context
def method_options(method: str, options: Dict) -> Tuple:
    """The options `method` reads, as a hashable cache key."""
    return tuple((name, options[name]) for name in METHOD_OPTIONS[method])


@dataclass
class Context:
    original: pd.DataFrame
    df: pd.DataFrame
    meta: object
    all_cols: List[str]
    selected: List[str]
    cols: List[str]
    dropped: List[str]
    X: np.ndarray
    method: str
    k: int
    options: Dict
    fit: ClusterFit
    irp: pd.DataFrame          # classes x indicator columns: share deprived
    rr: pd.DataFrame           # classes x indicator columns: share over the sample rate
    elevated: pd.DataFrame     # classes x indicator columns: RR >= RR_HIGH with >= MIN_DEPRIVED households
    archetypes: List[str]      # one short name per class
    constant: List[str]        # indicators with the same value for every household
    data_key: str = ""
    extras: Dict = field(default_factory=dict)

    @property
    def options_key(self) -> Tuple:
        return method_options(self.method, self.options)

    @property
    def all_options_key(self) -> Tuple:
        return tuple(sorted(self.options.items()))

    @property
    def method_label(self) -> str:
        return METHODS[self.method]

    @property
    def n_classes(self) -> int:
        return self.fit.k

    @property
    def class_names(self) -> List[str]:
        return [f"Class {i + 1}" for i in range(self.fit.k)]

    @property
    def stability_key(self) -> str:
        return fingerprint("boot", self.X, self.method, self.k, self.options_key, self.n_bootstrap)

    @property
    def n_bootstrap(self) -> int:
        return int(st.session_state.get("n_bootstrap", 30))

    def bootstrap_minutes(self, n: Optional[int] = None) -> float:
        per_fit = self.fit.stats.get("seconds", 1.0)  # a fit on an 80% subsample takes about as long as the full fit
        return max(per_fit * (n or self.n_bootstrap) / 60, 0.1)

    def stability(self) -> Optional[Dict]:
        """Bootstrap result for the current settings if it was run in this session."""
        if has_run(self.stability_key):
            return cached_bootstrap(self.X, self.method, self.k, self.options_key, self.n_bootstrap)
        return None

    def run_stability(self) -> Dict:
        result = cached_bootstrap(self.X, self.method, self.k, self.options_key, self.n_bootstrap)
        mark_run(self.stability_key)
        return result


def build_context(original: pd.DataFrame, df: pd.DataFrame, meta, all_cols: List[str], selected: List[str],
                  drop_pairs: bool, method: str, k: int, options: Dict) -> Context:
    dropped: List[str] = []
    cols = list(selected)
    if drop_pairs and len(cols) >= 2:
        frame = pd.DataFrame(binary_matrix(df, cols), columns=cols)
        cols, dropped, _ = drop_redundant(frame, cached_tetrachoric(frame), REDUNDANCY_THRESHOLD)
    X = binary_matrix(df, cols)
    options = resolve_options(options)
    fit = cached_fit(X, method, k, method_options(method, options))
    irp = calculate_item_response_probabilities(X, fit.labels, cols)
    rr = calculate_relative_risk_ratios(X, fit.labels, cols)
    irp.index = rr.index = [f"Class {i + 1}" for i in range(len(irp))]
    counts = irp.mul(fit.sizes[:len(irp)], axis=0).round()
    elevated = flag_elevated(rr, counts, RR_HIGH, MIN_DEPRIVED)
    constant = [col for col, j in zip(cols, range(X.shape[1])) if X[:, j].min() == X[:, j].max()]
    varying = [col for col in cols if col not in constant]
    names = [name_class(irp.loc[c, varying], rr.loc[c, varying], elevated.loc[c, varying]) for c in irp.index]
    return Context(original=original, df=df, meta=meta, all_cols=all_cols, selected=list(selected), cols=cols,
                   dropped=dropped, X=X, method=method, k=k, options=options, fit=fit, irp=irp, rr=rr,
                   elevated=elevated, archetypes=names, constant=constant, data_key=fingerprint(X))
