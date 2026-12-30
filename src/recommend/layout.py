"""A 3D map of the catalogue for the widget: where each product sits and what its region sells.

t-SNE of the unit item vectors (cosine) gives the coordinates; the axes are then turned so the
widest spread lies along x and the narrowest along y, and scaled into [-1, 1]. k-means on
the same vectors cuts the catalogue into small regions; a region gets a label when one word or
two-word phrase names at least a quarter of its products, and the clearest dozen are kept.
Everything is seeded, so an export is reproducible on one machine.
"""

from __future__ import annotations

import re
from collections import Counter
from itertools import pairwise
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

from recommend.models import unit_rows

LAYOUT_SEED = 42
PERPLEXITY = 30.0  # t-SNE's usual default; lowered for tiny catalogues, which need < n / 3
REGIONS = 60  # k-means clusters; most are too mixed to name
KMEANS_RESTARTS = 10
LABELS = 12  # at most this many named regions on the map
MIN_SHARE = 0.25  # a label must name at least this share of its region's products
MIN_PRODUCTS = 3  # ... and at least this many of them

_WORD = re.compile(r"[a-z]{3,}")
# words that say nothing about what a region sells
# fmt: off
_STOP = frozenset([
    "set", "pack", "assorted", "design",  # packaging
    "colour", "colours", "small", "large", "medium", "mini", "big", "giant",  # sizes
    "red", "pink", "blue", "white", "black", "green", "yellow", "purple", "orange",  # colours
    "ivory", "cream", "silver", "gold", "grey", "brown",
    "and", "the", "with", "for", "from",  # glue words
])
# fmt: on


def coordinates(
    vectors: np.ndarray, seed: int = LAYOUT_SEED, perplexity: float = PERPLEXITY
) -> np.ndarray:
    """(n, 3) positions: t-SNE on principal axes, variance x > z > y, scaled into [-1, 1]."""
    n = len(vectors)
    tsne = TSNE(
        n_components=3,
        metric="cosine",
        init="pca",
        perplexity=min(perplexity, (n - 1) / 3),
        random_state=seed,
    )
    xyz: np.ndarray = tsne.fit_transform(unit_rows(vectors).astype(np.float64))
    xyz -= xyz.mean(0)
    _, _, axes = np.linalg.svd(xyz, full_matrices=False)
    axes *= np.sign(axes[np.arange(3), np.abs(axes).argmax(1)])[:, None]  # fixed orientation
    xyz = xyz @ axes[[0, 2, 1]].T
    xyz -= (xyz.max(0) + xyz.min(0)) / 2
    xyz /= np.abs(xyz).max()
    return xyz


def regions(vectors: np.ndarray, k: int = REGIONS, seed: int = LAYOUT_SEED) -> np.ndarray:
    """k-means cluster index per item on the unit vectors."""
    k = min(k, len(vectors))
    kmeans = KMeans(n_clusters=k, n_init=KMEANS_RESTARTS, random_state=seed)
    assignment: np.ndarray = kmeans.fit_predict(unit_rows(vectors))
    return assignment


def terms(name: str) -> set[str]:
    """The words and adjacent two-word phrases of a product name, without sizes and colours."""
    words = [w for w in _WORD.findall(name.lower()) if w not in _STOP]
    return set(words) | {f"{a} {b}" for a, b in pairwise(words)}


def region_labels(
    names: list[str], assignment: np.ndarray, top: int = LABELS, min_share: float = MIN_SHARE
) -> dict[int, str]:
    """Return {region: label} for the clearest regions, at most `top` of them.

    A region's label is its term with the highest share × lift, kept when it names `min_share`
    of the region's products; each term labels one region, the purest region first.
    """
    per_item = [terms(n) for n in names]
    overall = Counter(t for ts in per_item for t in ts)
    ranked: dict[int, list[tuple[float, float, str]]] = {}
    for region in np.unique(assignment):
        members = np.flatnonzero(assignment == region)
        inside = Counter(t for i in members for t in per_item[i])
        scored = [
            (share * share / (overall[term] / len(names)), share, term)
            for term, share in ((t, count / len(members)) for t, count in inside.items())
            if share >= min_share and share * len(members) >= MIN_PRODUCTS
        ]
        if scored:
            ranked[int(region)] = sorted(scored, key=lambda s: (-s[0], s[2].count(" "), s[2]))
    labels: dict[int, str] = {}
    used: set[str] = set()
    for region in sorted(ranked, key=lambda r: (-ranked[r][0][1], r)):
        term = next((t for _, _, t in ranked[region] if t not in used), None)
        if term is not None and len(labels) < top:
            labels[region] = term.title()
            used.add(term)
    return labels


def product_map(vectors: np.ndarray, names: list[str]) -> dict[str, Any]:
    """The `map` object of model.json: int8 coordinates and the named regions."""
    xyz = coordinates(vectors)
    assignment = regions(vectors)
    named = region_labels(names, assignment)
    return {
        "q": np.rint(xyz * 127).astype(int).tolist(),
        "clusters": [
            {
                "label": label,
                "center": np.rint(np.median(xyz[assignment == region], axis=0) * 127)
                .astype(int)
                .tolist(),
                "n": int((assignment == region).sum()),
            }
            for region, label in named.items()
        ],
    }
