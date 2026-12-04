"""Genetic-algorithm search over clustering configurations.

Each candidate (chromosome) is a method (K-Modes or LCA), a number of classes K
and a mask over the indicators. Its fitness is the Zakat Effectiveness Score:

    ZES = w1 * silhouette + w2 * stability + w3 * balance + w4 * maqasid_separation

- silhouette: silhouette on Jaccard distances, rescaled from [-1, 1] to [0, 1]
- stability: mean adjusted Rand index over a few quick refits on 80% subsamples
- balance: smallest class size divided by largest class size
- maqasid_separation: twice the spread (standard deviation) of the Maqasid
  deprivation rate across classes, capped at 1

The search is seeded, so the same settings give the same result.
"""

import random
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import adjusted_rand_score, silhouette_score

from zakat_mpi.clustering import distance_matrix, fit_labels

SEED = 42
MODELS = ("kmodes", "lca")  # gene value 0 = K-Modes, 1 = LCA


@dataclass(frozen=True)
class Chromosome:
    model: int
    k: int
    mask: Tuple[int, ...]

    @property
    def method(self) -> str:
        return MODELS[self.model]

    @property
    def n_features(self) -> int:
        return sum(self.mask)


@dataclass
class Evaluation:
    chromosome: Chromosome
    zes: float
    components: Dict[str, float] = field(default_factory=dict)
    labels: Optional[np.ndarray] = None


@dataclass
class Generation:
    number: int
    best: float
    average: float
    worst: float
    std: float
    top: List[Evaluation]
    best_overall: Evaluation


@dataclass
class Weights:
    silhouette: float = 0.35
    stability: float = 0.25
    balance: float = 0.20
    maqasid: float = 0.20

    def normalised(self) -> "Weights":
        total = self.silhouette + self.stability + self.balance + self.maqasid
        if total <= 0:
            return Weights()
        return Weights(self.silhouette / total, self.stability / total, self.balance / total, self.maqasid / total)


class GeneticSearch:
    """Evolve (method, K, indicator mask) towards a higher Zakat Effectiveness Score."""

    def __init__(self, X: np.ndarray, maqasid_idx: Sequence[int], weights: Optional[Weights] = None,
                 k_range: Tuple[int, int] = (2, 8), mutation_rate: float = 0.15,
                 n_bootstrap: int = 5, min_features: int = 5, seed: int = SEED):
        self.X = np.asarray(X).astype(int)
        self.n_features = self.X.shape[1]
        self.maqasid_idx = set(maqasid_idx)
        self.weights = (weights or Weights()).normalised()
        self.k_min, self.k_max = k_range
        self.mutation_rate = mutation_rate
        self.n_bootstrap = n_bootstrap
        self.min_features = min(min_features, self.n_features)
        self.rng = random.Random(seed)
        self.np_rng = np.random.RandomState(seed)
        self._cache: Dict[Chromosome, Evaluation] = {}

    # ---- genetic operators -------------------------------------------------
    def random_chromosome(self) -> Chromosome:
        mask = [self.rng.randint(0, 1) for _ in range(self.n_features)]
        while sum(mask) < self.min_features:
            mask[self.rng.randrange(self.n_features)] = 1
        return Chromosome(self.rng.randint(0, 1), self.rng.randint(self.k_min, self.k_max), tuple(mask))

    def crossover(self, a: Chromosome, b: Chromosome) -> Chromosome:
        model = self.rng.choice([a.model, b.model])
        k = (a.k + b.k) // 2 if self.rng.random() < 0.5 else self.rng.choice([a.k, b.k])
        point = self.rng.randint(1, self.n_features - 1)
        return Chromosome(model, k, a.mask[:point] + b.mask[point:])

    def mutate(self, c: Chromosome) -> Chromosome:
        model, k, mask = c.model, c.k, list(c.mask)
        if self.rng.random() < self.mutation_rate:
            model = 1 - model
        if self.rng.random() < self.mutation_rate:
            k = max(self.k_min, min(self.k_max, k + self.rng.randint(-2, 2)))
        for i in range(len(mask)):
            if self.rng.random() < self.mutation_rate:
                mask[i] = 1 - mask[i]
        while sum(mask) < self.min_features:
            mask[self.rng.randrange(len(mask))] = 1
        return Chromosome(model, k, tuple(mask))

    # ---- fitness -----------------------------------------------------------
    def evaluate(self, c: Chromosome) -> Evaluation:
        if c in self._cache:
            return self._cache[c]
        result = self._evaluate(c)
        self._cache[c] = result
        return result

    def _evaluate(self, c: Chromosome) -> Evaluation:
        idx = [i for i, m in enumerate(c.mask) if m]
        if len(idx) < 3:
            return Evaluation(c, 0.0)
        X = self.X[:, idx]
        quick = {"lca_kwargs": {"max_iter": 50, "n_init": 3}, "kmodes_kwargs": {"n_init": 3}}
        try:
            labels, _ = fit_labels(X, c.method, c.k, **quick)
        except Exception as exc:  # a configuration that cannot be fitted scores zero
            return Evaluation(c, 0.0, {"error": str(exc)})
        labels = np.asarray(labels)
        if len(np.unique(labels)) < 2:
            return Evaluation(c, 0.0, {"error": "single class"}, labels)

        try:
            sil = silhouette_score(distance_matrix(X), labels, metric="precomputed")
            silhouette = max(0.0, (sil + 1) / 2)
        except ValueError:
            silhouette = 0.0

        boot = {"lca_kwargs": {"max_iter": 30, "n_init": 2}, "kmodes_kwargs": {"n_init": 2}}
        aris = []
        for _ in range(self.n_bootstrap):
            sample = self.np_rng.choice(len(X), size=int(0.8 * len(X)), replace=False)
            try:
                boot_labels, _ = fit_labels(X[sample], c.method, c.k, **boot)
                aris.append(max(0.0, adjusted_rand_score(labels[sample], boot_labels)))
            except Exception:
                continue
        stability = float(np.mean(aris)) if aris else 0.0

        sizes = np.bincount(labels)
        sizes = sizes[sizes > 0]
        balance = float(sizes.min() / sizes.max())

        maqasid = 0.0
        maq_cols = [j for j, i in enumerate(idx) if i in self.maqasid_idx]
        if len(maq_cols) >= 2:
            rates = [X[labels == cl][:, maq_cols].mean() for cl in np.unique(labels)]
            maqasid = float(min(1.0, np.std(rates) * 2))

        w = self.weights
        zes = w.silhouette * silhouette + w.stability * stability + w.balance * balance + w.maqasid * maqasid
        components = {"silhouette": silhouette, "stability": stability, "balance": balance, "maqasid": maqasid}
        return Evaluation(c, float(zes), components, labels)

    # ---- evolution ---------------------------------------------------------
    def run(self, population_size: int = 30, n_generations: int = 10, elite_size: int = 5,
            on_evaluate: Optional[Callable[[int, int, int], None]] = None) -> Iterator[Generation]:
        """Yield one Generation report per generation; `on_evaluate(gen, i, n)` reports progress within it."""
        elite_size = max(1, min(elite_size, population_size))
        population = [self.random_chromosome() for _ in range(population_size)]
        best_overall: Optional[Evaluation] = None
        for gen in range(1, n_generations + 1):
            evaluations = []
            for i, chrom in enumerate(population, start=1):
                evaluations.append(self.evaluate(chrom))
                if on_evaluate:
                    on_evaluate(gen, i, len(population))
            evaluations.sort(key=lambda e: e.zes, reverse=True)
            scores = np.array([e.zes for e in evaluations])
            if best_overall is None or evaluations[0].zes > best_overall.zes:
                best_overall = evaluations[0]
            yield Generation(gen, float(scores.max()), float(scores.mean()), float(scores.min()),
                             float(scores.std()), evaluations[:5], best_overall)

            elite = [e.chromosome for e in evaluations[:elite_size]]
            population = list(elite)
            while len(population) < population_size:
                child = self.crossover(self.rng.choice(elite), self.rng.choice(elite))
                population.append(self.mutate(child))
