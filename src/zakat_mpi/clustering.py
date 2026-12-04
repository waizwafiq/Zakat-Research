"""Fit and compare the clustering methods for binary deprivation data.

Every fit returns labels ordered by class size (class 0 is the largest), so a
class keeps the same position and colour across methods, tables and exports.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)

from zakat_mpi.features import perform_mca
from zakat_mpi.models import HierarchicalJaccardModel, KModesModel, LatentClassModel

SEED = 42

METHODS: Dict[str, str] = {
    "lca": "Latent class analysis",
    "kmodes": "K-Modes",
    "hac_jaccard": "Hierarchical (Jaccard)",
    "hac_mca": "Hierarchical on MCA",
}

DEFAULT_OPTIONS: Dict[str, object] = {
    "kmodes_init": "huang",     # K-Modes initialisation: 'huang' or 'cao'
    "hac_linkage": "average",   # linkage on Jaccard distances
    "mca_components": 5,        # MCA dimensions kept before clustering
    "mca_linkage": "ward",      # linkage on MCA coordinates
}


@dataclass
class ClusterFit:
    """A fitted clustering of the households."""

    method: str
    k: int
    labels: np.ndarray
    stats: Dict[str, float] = field(default_factory=dict)
    membership: Optional[np.ndarray] = None  # LCA posterior class probabilities, columns in label order

    @property
    def sizes(self) -> np.ndarray:
        return np.bincount(self.labels, minlength=self.k)


def resolve_options(options: Optional[Dict] = None) -> Dict:
    return {**DEFAULT_OPTIONS, **(options or {})}


def distance_matrix(X: np.ndarray, metric: str = "jaccard") -> np.ndarray:
    """Square matrix of pairwise distances between binary rows ('jaccard', 'hamming' or 'dice')."""
    return squareform(np.nan_to_num(pdist(np.asarray(X).astype(bool), metric=metric)))


def mca_coordinates(X: np.ndarray, n_components: int) -> np.ndarray:
    frame = pd.DataFrame(np.asarray(X).astype(int))
    frame.columns = [f"v{i}" for i in range(frame.shape[1])]
    return perform_mca(frame, n_components=n_components)["coordinates"].values


def fit_labels(X: np.ndarray, method: str, k: int, options: Optional[Dict] = None,
               lca_kwargs: Optional[Dict] = None, kmodes_kwargs: Optional[Dict] = None):
    """Cluster `X` and return (labels, fitted model or None)."""
    opts = resolve_options(options)
    if method == "lca":
        model = LatentClassModel()
        model.set_params(n_classes=k, random_state=SEED, **(lca_kwargs or {}))
        return model.fit_predict(X), model
    if method == "kmodes":
        model = KModesModel()
        model.set_params(n_clusters=k, init_method=opts["kmodes_init"], random_state=SEED, **(kmodes_kwargs or {}))
        return model.fit_predict(X), model
    if method == "hac_jaccard":
        model = HierarchicalJaccardModel()
        model.set_params(n_clusters=k, linkage=opts["hac_linkage"])
        return model.fit_predict(X), model
    if method == "hac_mca":
        coords = mca_coordinates(X, int(opts["mca_components"]))
        tree = linkage(coords, method=str(opts["mca_linkage"]))
        return fcluster(tree, t=k, criterion="maxclust") - 1, None
    raise ValueError(f"Unknown clustering method '{method}'")


def order_by_size(labels: np.ndarray, membership: Optional[np.ndarray] = None
                  ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Relabel to 0..k-1 with class 0 the largest; reorder membership columns to match."""
    present, dense = np.unique(np.asarray(labels), return_inverse=True)
    counts = np.bincount(dense)
    order = np.argsort(-counts, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    if membership is not None:
        membership = membership[:, present][:, order]
    return rank[dense], membership


def internal_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Silhouette on Jaccard distances, Davies-Bouldin and Calinski-Harabasz."""
    k = len(np.unique(labels))
    if k < 2 or k >= len(labels):
        return {"silhouette_jaccard": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    X = np.asarray(X, dtype=float)
    return {
        "silhouette_jaccard": float(silhouette_score(distance_matrix(X), labels, metric="precomputed")),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }


def fit_clustering(X: np.ndarray, method: str, k: int, options: Optional[Dict] = None) -> ClusterFit:
    """Fit one method at one K, with labels ordered by size and fit statistics."""
    X = np.asarray(X).astype(int)
    labels, model = fit_labels(X, method, k, options)
    membership = model.predict_proba(X) if method == "lca" else None
    labels, membership = order_by_size(labels, membership)
    stats = internal_metrics(X, labels)
    if method == "lca":
        stats.update({key: float(val) for key, val in model.get_model_fit_statistics().items() if val is not None})
    return ClusterFit(method=method, k=int(len(np.unique(labels))), labels=labels, stats=stats, membership=membership)


def clusterer(method: str, k: int, options: Optional[Dict] = None) -> Callable[[np.ndarray], np.ndarray]:
    """Function X -> labels, for bootstrap resampling."""
    return lambda X: fit_labels(np.asarray(X).astype(int), method, k, options)[0]


# fit(X, method, k, options) -> ClusterFit; lets a caller cache or report progress per fit.
FitFunction = Callable[[np.ndarray, str, int, Optional[Dict]], ClusterFit]


def scan_k(X: np.ndarray, method: str, k_values: Iterable[int], options: Optional[Dict] = None,
           fit: FitFunction = fit_clustering) -> pd.DataFrame:
    """Fit statistics for each K: internal metrics, smallest class share, and BIC/AIC/entropy for LCA."""
    rows = []
    for k in k_values:
        result = fit(X, method, k, options)
        rows.append({"K": k, "smallest_share": float(result.sizes.min() / len(result.labels)), **result.stats})
    return pd.DataFrame(rows)


def compare_methods(X: np.ndarray, k: int, options: Optional[Dict] = None,
                    methods: Iterable[str] = tuple(METHODS),
                    fit: FitFunction = fit_clustering) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every method at K; return (metrics table, pairwise adjusted Rand index between methods)."""
    fits = {m: fit(X, m, k, options) for m in methods}
    table = pd.DataFrame([
        {"Method": METHODS[m], "Classes": f.k,
         "Class sizes": " / ".join(str(s) for s in f.sizes),
         "Silhouette (Jaccard)": f.stats.get("silhouette_jaccard"),
         "Davies-Bouldin": f.stats.get("davies_bouldin"),
         "Calinski-Harabasz": f.stats.get("calinski_harabasz")}
        for m, f in fits.items()
    ])
    names = [METHODS[m] for m in fits]
    ari = pd.DataFrame(
        [[adjusted_rand_score(fits[a].labels, fits[b].labels) for b in fits] for a in fits],
        index=names, columns=names,
    )
    return table, ari
