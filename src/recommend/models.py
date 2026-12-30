"""The recommenders. Each is fitted on train baskets and ranks catalogue items for a basket.

Ties are broken by item id so that every method is deterministic and the browser port
(`web/`) can reproduce the exact lists. Items are product codes here and catalogue indices in
`export.py`; the ranking helpers take either.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar, get_args

import numpy as np
import pandas as pd

Item = TypeVar("Item", str, int)
Basket = list[str]
Ranked = list[tuple[str, float]]
Neighbors = dict[str, list[tuple[str, float]]]
Weighting = Literal["cosine", "jaccard", "asymmetric"]


class Recommender(Protocol):
    """What the evaluation needs from a fitted or loaded model."""

    name: str

    def recommend(self, basket: Basket, k: int) -> Ranked: ...


def top_k(
    scores: Mapping[Item, float], k: int, exclude: Collection[Item]
) -> list[tuple[Item, float]]:
    """Return the `k` highest scores, ties by id, never an excluded item."""
    items = [(i, s) for i, s in scores.items() if i not in exclude]
    items.sort(key=lambda t: (-t[1], t[0]))
    return items[:k]


def sum_neighbors(
    neighbors: Mapping[Item, Iterable[tuple[Item, float]]], basket: Sequence[Item], k: int
) -> list[tuple[Item, float]]:
    """Rank items by the sum of their weights in the neighbour lists of the basket's items.

    The browser reproduces exactly this rule.
    """
    scores: dict[Item, float] = defaultdict(float)
    for item in basket:
        for other, score in neighbors.get(item, []):
            scores[other] += score
    return top_k(scores, k, set(basket))


def unit_rows(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to length one; an all-zero row stays zero."""
    unit: np.ndarray = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return unit


def embedding_rank(
    ids: Sequence[Item], vectors: np.ndarray, basket: Sequence[Item], k: int
) -> list[tuple[Item, float]]:
    """Rank items by cosine to the mean of the basket's unit vectors; basket items excluded.

    Scores are rounded to 1e-6 before the tie rule so that float64 and float32 ports agree.
    """
    index = {item: n for n, item in enumerate(ids)}
    rows = [index[i] for i in basket if i in index]
    if not rows:
        return []
    unit = unit_rows(vectors.astype(np.float64))
    scores = unit @ unit[rows].mean(0)
    return top_k({ids[n]: round(float(s), 6) for n, s in enumerate(scores)}, k, set(basket))


class Popularity:
    """Items ranked by how many train baskets held them."""

    name = "popularity"

    def fit(self, baskets: list[Basket]) -> Popularity:
        return self.load(Counter(i for b in baskets for i in b))

    def load(self, counts: Mapping[str, int]) -> Popularity:
        self.counts = dict(counts)
        return self

    def recommend(self, basket: Basket, k: int) -> Ranked:
        return top_k({i: float(c) for i, c in self.counts.items()}, k, set(basket))


class NeighborModel:
    """An item-item model shipped as a neighbour list per item and scored by `sum_neighbors`."""

    name: str
    neighbors: Neighbors

    def load(self, neighbors: Mapping[str, Iterable[Sequence[Any]]]) -> NeighborModel:
        """Take `neighbors.json`: {item: [[other, weight], ...]}."""
        self.neighbors = {item: [(o, s) for o, s in row] for item, row in neighbors.items()}
        return self

    @property
    def params(self) -> int:
        """Weights shipped: one per neighbour entry."""
        return sum(len(v) for v in self.neighbors.values())

    def recommend(self, basket: Basket, k: int) -> Ranked:
        return sum_neighbors(self.neighbors, basket, k)


class CoOccurrence(NeighborModel):
    """Item-item similarity over basket co-counts c_ij, the top `neighbors` kept per item.

    cosine: c_ij / sqrt(c_i c_j); jaccard: c_ij / (c_i + c_j - c_ij); asymmetric:
    c_ij / (c_i^alpha c_j^(1 - alpha)), which is cosine at alpha 0.5.
    """

    name = "cooccurrence"

    def __init__(self, neighbors: int = 20, weighting: Weighting = "cosine", alpha: float = 0.5):
        if weighting not in get_args(Weighting):
            raise ValueError(f"weighting must be one of {get_args(Weighting)}, got {weighting!r}")
        self.n_neighbors = neighbors
        self.weighting = weighting
        self.alpha = 0.5 if weighting == "cosine" else alpha

    def fit(self, baskets: list[Basket]) -> CoOccurrence:
        rows = pd.DataFrame(
            [(n, i) for n, b in enumerate(baskets) for i in b], columns=["basket", "item"]
        )
        counts = rows["item"].value_counts()
        pairs = rows.merge(rows, on="basket")
        pairs = pairs[pairs["item_x"] != pairs["item_y"]]
        co = pairs.groupby(["item_x", "item_y"]).size().rename("c").reset_index()
        ci = counts.loc[co["item_x"]].to_numpy().astype(float)
        cj = counts.loc[co["item_y"]].to_numpy().astype(float)
        if self.weighting == "jaccard":
            co["score"] = co["c"] / (ci + cj - co["c"])
        else:
            co["score"] = co["c"] / (ci**self.alpha * cj ** (1 - self.alpha))
        self.neighbors = {}
        for item, group in co.groupby("item_x"):
            best = group.sort_values(["score", "item_y"], ascending=[False, True])
            best = best.head(self.n_neighbors)
            self.neighbors[str(item)] = list(
                zip(best["item_y"], best["score"].astype(float), strict=True)
            )
        return self


class EASE(NeighborModel):
    """Embarrassingly shallow autoencoder (Steck, 2019), truncated to neighbour lists.

    The item-item weights are fitted in closed form, B = -P / diag(P) with
    P = (X^T X + lam I)^-1 and a zero diagonal, where X is the binary basket-item matrix. For the
    browser each item keeps its `neighbors` weights of largest magnitude, negative ones
    included; a basket is scored by summing them, the same rule as co-occurrence.
    """

    name = "ease"

    def __init__(self, lam: float = 10.0, neighbors: int = 30):
        self.lam = lam
        self.n_neighbors = neighbors

    def fit(self, baskets: list[Basket]) -> EASE:
        self.ids = sorted({i for b in baskets for i in b})
        index = {item: n for n, item in enumerate(self.ids)}
        x = np.zeros((len(baskets), len(self.ids)))
        for row, b in enumerate(baskets):
            x[row, [index[i] for i in b]] = 1.0
        gram = x.T @ x + self.lam * np.eye(len(self.ids))
        p = np.linalg.inv(gram)
        self.weights = -p / np.diag(p)[None, :]
        np.fill_diagonal(self.weights, 0.0)
        order = np.arange(len(self.ids))
        self.neighbors = {}
        for n, item in enumerate(self.ids):
            row = self.weights[n]
            keep = np.lexsort((order, -np.abs(row)))[: self.n_neighbors]
            keep = keep[row[keep] != 0]
            self.neighbors[item] = [(self.ids[j], float(row[j])) for j in keep]
        return self

    def recommend_dense(self, basket: Basket, k: int) -> Ranked:
        """Rank with the untruncated weights, to measure what the neighbour lists give away."""
        index = {item: n for n, item in enumerate(self.ids)}
        rows = [index[i] for i in basket if i in index]
        scores = self.weights[rows].sum(0) if rows else np.zeros(len(self.ids))
        return top_k(dict(zip(self.ids, scores.tolist(), strict=True)), k, set(basket))


def basket_pairs(baskets: list[Basket], index: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return every ordered pair of distinct items in a basket and the basket count per item.

    Pairs are `[centre, context]` rows of item indices.
    """
    counts = np.zeros(len(index))
    chunks = []
    for b in baskets:
        idx = np.fromiter((index[i] for i in b), dtype=np.int64, count=len(b))
        counts[idx] += 1
        centre, context = np.meshgrid(idx, idx, indexing="ij")
        keep = centre != context
        chunks.append(np.stack([centre[keep], context[keep]], 1))
    return np.concatenate(chunks), counts


@dataclass(frozen=True)
class Recipe:
    """The training settings of item2vec; `recommend-train` searches around these defaults."""

    dim: int = 64
    negatives: int = 5
    epochs: int = 10
    batch_size: int = 16384
    learning_rate: float = 0.025
    lr_decay: bool = True  # linear decay to zero over all steps
    subsample: float = 0.0  # word2vec frequent-item threshold t; 0 keeps every pair


class ItemEmbedding:
    """item2vec: skip-gram with negative sampling over every ordered pair inside a basket.

    A candidate is ranked by cosine between the mean of the basket's unit input vectors and its
    own unit input vector (on the validation split this beat the trained dot product).
    """

    name = "item2vec"

    def __init__(self, recipe: Recipe | None = None, seed: int = 42):
        self.recipe = recipe or Recipe()
        self.seed = seed  # torch initialisation and sampling

    def fit(self, baskets: list[Basket]) -> ItemEmbedding:
        # torch takes seconds to import and only fitting needs it
        from recommend import sgns

        self.ids = sorted({i for b in baskets for i in b})
        pairs, counts = basket_pairs(baskets, {item: n for n, item in enumerate(self.ids)})
        fitted = sgns.fit(pairs, counts, self.recipe, self.seed)
        self.vectors = fitted.vectors
        self.last_loss = fitted.last_loss
        self.n_pairs = fitted.n_pairs
        self.device = fitted.device
        return self

    @property
    def params(self) -> int:
        """Weights trained: an input and an output vector per item."""
        return 2 * len(self.ids) * self.recipe.dim

    def load(self, ids: list[str], vectors: np.ndarray) -> ItemEmbedding:
        self.ids = list(ids)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        return self

    def recommend(self, basket: Basket, k: int) -> Ranked:
        return embedding_rank(self.ids, self.vectors, basket, k)
