"""Fit the item-embedding model, choosing its recipe on a validation split first.

    recommend-train --config configs/item2vec.yaml
    recommend-train --config configs/smoke.yaml --set seed=7

With `search: true` every grid combination is fitted on baskets before VALIDATION_DATE and
scored (leave-one-out HR@10) on the baskets between VALIDATION_DATE and the test split; the
best is refitted on all train baskets. Writes `runs/<timestamp>-<name>/` with `config.yaml`
(the recipe actually fitted), `search.json`, `embedding.npy`, `ids.json`, `summary.json`.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from recommend import data
from recommend.cli import parser, utf8_console
from recommend.config import load_config
from recommend.evaluate import search, write_search
from recommend.models import Basket, ItemEmbedding, Recipe
from recommend.runs import DATA_DIR, RUNS_DIR, new_run_dir, run_summary, write_config, write_json

SEARCHED = ("dim", "epochs", "learning_rate", "negatives", "subsample")  # the `grid_*` fields


@dataclass
class TrainConfig:
    """`configs/*.yaml` of `recommend-train`; the recipe defaults are `models.Recipe`."""

    name: str = "item2vec"
    dim: int = Recipe.dim
    negatives: int = Recipe.negatives
    epochs: int = Recipe.epochs
    batch_size: int = Recipe.batch_size
    learning_rate: float = Recipe.learning_rate
    lr_decay: bool = Recipe.lr_decay
    subsample: float = Recipe.subsample
    seed: int = 42  # torch initialisation and sampling
    search: bool = False  # try every grid combination on the validation split first
    grid_dim: list[int] = field(default_factory=lambda: [32, 64])
    grid_epochs: list[int] = field(default_factory=lambda: [5, 10, 20])
    grid_learning_rate: list[float] = field(default_factory=lambda: [0.01, 0.025])
    grid_negatives: list[int] = field(default_factory=lambda: [5, 10])
    grid_subsample: list[float] = field(default_factory=lambda: [0.0, 1e-4])
    data_dir: str = str(DATA_DIR)
    runs_dir: str = str(RUNS_DIR)


def fit(cfg: TrainConfig, baskets: list[Basket], searched: dict[str, Any]) -> ItemEmbedding:
    """Fit the recipe of `cfg`, with `searched` overriding any of SEARCHED."""
    settings = {k: getattr(cfg, k) for k in (*SEARCHED, "batch_size", "lr_decay")} | searched
    return ItemEmbedding(Recipe(**settings), seed=cfg.seed).fit(baskets)


def recipes(cfg: TrainConfig) -> list[dict[str, Any]]:
    """Return every combination of the `grid_*` values."""
    values = (getattr(cfg, f"grid_{k}") for k in SEARCHED)
    return [dict(zip(SEARCHED, v, strict=True)) for v in itertools.product(*values)]


def run(cfg: TrainConfig) -> Path:
    """Search (if asked), fit and write a run directory; return its path."""
    run_dir = new_run_dir(cfg.runs_dir, cfg.name)
    frame = data.load_baskets(Path(cfg.data_dir))
    train, _ = data.split(frame)
    chosen: dict[str, Any] = {}
    if cfg.search:
        n_items = len(data.load_catalogue(Path(cfg.data_dir)))
        trials, best = search(frame, n_items, recipes(cfg), lambda r, b: fit(cfg, b, r))
        chosen = {k: best[k] for k in SEARCHED}
        write_search(run_dir, trials, chosen)
    write_config(run_dir, asdict(cfg) | chosen)
    t0 = time.time()
    model = fit(cfg, train, chosen)
    seconds = time.time() - t0
    np.save(run_dir / "embedding.npy", model.vectors)
    write_json(run_dir / "ids.json", model.ids)
    write_json(
        run_dir / "summary.json",
        {
            **run_summary(cfg.name, model.name, seconds, model.params),
            "recipe": {k: getattr(model.recipe, k) for k in (*SEARCHED, "lr_decay")},
            "device": model.device,
            "n_train": len(train),
            "n_pairs": model.n_pairs,
            "n_items": len(model.ids),
            "last_loss": round(model.last_loss, 4),
        },
    )
    print(f"done: {len(model.ids)} items, loss {model.last_loss:.4f}, {seconds:.0f}s -> {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    utf8_console()
    p = parser(__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = p.parse_args(argv)
    run(load_config(TrainConfig, a.config, a.set))


if __name__ == "__main__":
    main()
