"""Export the three browser methods and the catalogue as JSON, plus fixtures for the JS port.

    recommend-export --run runs/<item2vec run> --out artifacts/shop

Popularity is read from the latest `*-popularity` run. The neighbour lists come from the latest
`*-cooccurrence` or `*-ease` run, whichever scored higher on the validation split (or from
`--neighbors`), and `model.json["neighbors_method"]` names it; the browser scores both the same
way, so it ships exactly what was evaluated. `model.json` holds the popular list, the
neighbours, the int8 item vectors and the 3D map of the catalogue (`layout.py`); every id is an
index into `catalogue.json` (id, name, train baskets, median price), and `shop` counts the
train orders. `predict_*` below are the reference the widget reproduces;
`web/fixtures/recommend.json` replays them on 40 test baskets.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from recommend import data
from recommend.cli import parser, utf8_console
from recommend.evaluate import holdouts
from recommend.layout import product_map
from recommend.models import Basket, embedding_rank, sum_neighbors
from recommend.protocol import HOLDOUT_SEED, TOP_K
from recommend.runs import DATA_DIR, RUNS_DIR, read_json, write_json

FORMAT_VERSION = "1.4.0"  # of model.json; the widget has its own version
POPULAR = 200  # best sellers shipped
TEST_BASKETS = 200  # real orders for "Load a real order"
MAX_BASKET = 8  # the widget's real orders: items in total, the hidden one included
FIXTURE_BASKETS = 40
SCORE_SCALE = 10000  # neighbour weights are stored as integers

Model = dict[str, Any]  # model.json


def quantise(vectors: np.ndarray) -> tuple[list[list[int]], list[float]]:
    """Per-item symmetric int8: `dequantise(q, scale)` is the vector to within one step."""
    amax = np.maximum(np.abs(vectors).max(1), 1e-8)
    scales = amax / 127.0
    q = np.clip(np.rint(vectors / scales[:, None]), -127, 127).astype(int)
    return q.tolist(), [float(f"{s:.6g}") for s in scales]


def dequantise(q: list[list[int]], scales: list[float]) -> np.ndarray:
    """The browser's view of the vectors: int8 rows times one scale per item."""
    return np.asarray(q, dtype=np.float64) * np.asarray(scales, dtype=np.float64)[:, None]


# The reference the widget reproduces; items are catalogue indices.


def predict_popular(model: Model, basket: list[int], k: int = TOP_K) -> list[int]:
    """The best sellers not in the basket, in order."""
    exclude = set(basket)
    return [i for i in model["popular"] if i not in exclude][:k]


def predict_cooccurrence(model: Model, basket: list[int], k: int = TOP_K) -> list[int]:
    """Sum the integer neighbour scores over the basket, ties by index (co-occurrence or EASE)."""
    neighbors = {int(item): row for item, row in model["neighbors"].items()}
    return [i for i, _ in sum_neighbors(neighbors, basket, k)]


def predict_embedding(model: Model, basket: list[int], k: int = TOP_K) -> list[int]:
    """Rank by cosine to the basket's mean unit vector, on the dequantised int8 vectors."""
    emb = model["embedding"]
    vectors = dequantise(emb["q"], emb["scale"])
    return [i for i, _ in embedding_rank(range(len(vectors)), vectors, basket, k)]


# Keyed like the widget's methods: "cooccurrence" is the "Bought together" slot, whichever
# neighbour model fills it.
PREDICT = {
    "popularity": predict_popular,
    "cooccurrence": predict_cooccurrence,
    "item2vec": predict_embedding,
}


# Which runs are exported.


def finished_runs(runs_dir: Path, name: str) -> list[Path]:
    """Run directories named `*-<name>` that have a `summary.json`, oldest first."""
    return sorted(d for d in runs_dir.glob(f"*-{name}") if (d / "summary.json").exists())


def latest_run(runs_dir: Path, name: str) -> Path:
    """Return the newest finished run of a name."""
    runs = finished_runs(runs_dir, name)
    if not runs:
        raise FileNotFoundError(f"no run named {name!r} under {runs_dir}")
    return runs[-1]


def neighbors_run(runs_dir: Path) -> Path:
    """Pick the latest co-occurrence or EASE run with the higher validation HR@10.

    A run without a validation score counts as 0; on a tie co-occurrence wins.
    """
    runs = [
        found[-1] for name in ("cooccurrence", "ease") if (found := finished_runs(runs_dir, name))
    ]
    if not runs:
        raise FileNotFoundError(f"no co-occurrence or EASE run under {runs_dir}")
    return max(
        runs, key=lambda r: read_json(r / "summary.json").get("validation", {}).get("hr10", 0)
    )


def latest_eval(runs_dir: Path) -> dict[str, dict[str, Any]]:
    """Return {run name: eval numbers} of the newest evaluated run of each name."""
    out: dict[str, dict[str, Any]] = {}
    for f in sorted(runs_dir.glob("*/eval.json")):
        e = read_json(f)
        name = read_json(f.with_name("summary.json"))["name"]
        out[name] = {k: e[k] for k in ("hr10", "mrr10", "coverage10", "n", "model")}
    return out


# The parts of model.json.


def popular_list(run_dir: Path, index: dict[str, int]) -> list[int]:
    """The POPULAR best sellers of a popularity run as catalogue indices, ties by code."""
    counts = read_json(run_dir / "popular.json")
    return [index[i] for i in sorted(counts, key=lambda i: (-counts[i], i))[:POPULAR]]


def neighbor_lists(run_dir: Path, index: dict[str, int]) -> dict[str, list[list[int]]]:
    """Return {catalogue index: [[index, weight × SCORE_SCALE], …]}, keys as strings."""
    return {
        str(index[item]): [[index[o], round(s * SCORE_SCALE)] for o, s in row]
        for item, row in read_json(run_dir / "neighbors.json").items()
    }


def catalogue_vectors(run_dir: Path, index: dict[str, int]) -> np.ndarray:
    """Return the item2vec run's vectors in catalogue order; a product it never saw is 0."""
    vectors = np.load(run_dir / "embedding.npy")
    full = np.zeros((len(index), vectors.shape[1]), dtype=np.float32)
    for code, row in zip(read_json(run_dir / "ids.json"), vectors, strict=True):
        full[index[code]] = row
    return full


def real_orders(test: list[Basket], index: dict[str, int]) -> list[dict[str, Any]]:
    """Draw a seeded sample of the test cases short enough to read.

    Each order keeps its leave-one-out split, `{"items": visible, "hidden": item}`: "Load a real
    order" puts both in the basket, the parity fixtures rank from `items`.
    """
    cases = [c for c in holdouts(test) if len(c[0]) + 1 <= MAX_BASKET]
    picked = random.Random(HOLDOUT_SEED).sample(cases, min(TEST_BASKETS, len(cases)))
    return [
        {"items": [index[i] for i in visible], "hidden": index[hidden]}
        for visible, hidden in picked
    ]


def parity_cases(model: Model) -> list[dict[str, Any]]:
    """The expected top ten of every method for the first FIXTURE_BASKETS real orders."""
    return [
        {
            "items": b["items"],
            "expected": {name: fn(model, b["items"]) for name, fn in PREDICT.items()},
        }
        for b in model["test_baskets"][:FIXTURE_BASKETS]
    ]


def compact(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def kilobytes(n_bytes: int) -> int:
    return round(n_bytes / 1024)


def export(  # noqa: PLR0913 - every argument after out_dir is a keyword-only override
    run_dir: Path,
    out_dir: Path,
    *,
    data_dir: Path = DATA_DIR,
    runs_dir: Path = RUNS_DIR,
    fixtures_dir: Path = Path("web/fixtures"),
    popularity_run: Path | None = None,
    neighbors_from: Path | None = None,
) -> dict[str, Any]:
    """Write catalogue.json, model.json, export.json and the parity fixtures.

    `run_dir` is the item2vec run; the popularity and neighbour runs default to the ones the
    module docstring describes. Returns the contents of export.json.
    """
    catalogue = data.load_catalogue(data_dir)
    index = {c["id"]: n for n, c in enumerate(catalogue)}
    _, test = data.split(data.load_baskets(data_dir))
    t0 = time.time()
    neighbors_from = neighbors_from or neighbors_run(runs_dir)
    vectors = catalogue_vectors(run_dir, index)
    q, scale = quantise(vectors)
    model = {
        "version": FORMAT_VERSION,
        "popular": popular_list(popularity_run or latest_run(runs_dir, "popularity"), index),
        "neighbors": neighbor_lists(neighbors_from, index),
        "neighbors_method": read_json(neighbors_from / "summary.json")["model"],
        "embedding": {"dim": int(vectors.shape[1]), "q": q, "scale": scale},
        "map": product_map(vectors, [c["name"] for c in catalogue]),
        "metrics": latest_eval(runs_dir),
        "shop": data.load_shop(data_dir),
        "test_baskets": real_orders(test, index),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "catalogue.json").write_text(compact(catalogue) + "\n", encoding="utf-8")
    (out_dir / "model.json").write_text(compact(model) + "\n", encoding="utf-8")
    write_json(fixtures_dir / "recommend.json", {"cases": parity_cases(model)})
    stats = {
        "items": len(catalogue),
        "popular": len(model["popular"]),
        "neighbors": sum(len(v) for v in model["neighbors"].values()),
        "neighbors_method": model["neighbors_method"],
        "embedding_dim": model["embedding"]["dim"],
        "size_kb": {
            **{
                f: kilobytes((out_dir / f).stat().st_size) for f in ("catalogue.json", "model.json")
            },
            **{
                part: kilobytes(len(compact(model[part])))
                for part in ("neighbors", "embedding", "map")
            },
        },
        "seconds": round(time.time() - t0, 1),
    }
    write_json(out_dir / "export.json", stats)
    return stats


def main(argv: list[str] | None = None) -> None:
    utf8_console()
    p = parser(__doc__)
    p.add_argument("--run", required=True, type=Path, help="item2vec run dir")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--runs", type=Path, default=RUNS_DIR)
    p.add_argument("--popularity", type=Path, default=None, help="run dir; default: the latest")
    p.add_argument(
        "--neighbors",
        type=Path,
        default=None,
        help="co-occurrence or EASE run dir; default: see above",
    )
    a = p.parse_args(argv)
    stats = export(
        a.run,
        a.out,
        data_dir=a.data_dir,
        runs_dir=a.runs,
        popularity_run=a.popularity,
        neighbors_from=a.neighbors,
    )
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
