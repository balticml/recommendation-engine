"""Baselines as run dirs: popularity, co-occurrence, EASE, and an open LLM asked in plain words.

    recommend-baseline --config configs/baseline-popularity.yaml
    recommend-baseline --config configs/baseline-cooccurrence-cosine.yaml
    recommend-baseline --config configs/baseline-cooccurrence.yaml
    recommend-baseline --config configs/baseline-ease.yaml
    recommend-baseline --config configs/baseline-qwen2.5-7b.yaml             # Ollama, free answers
    recommend-baseline --config configs/baseline-qwen2.5-7b-candidates.yaml  # picks from 100 names
    recommend-baseline --rematch runs/<LLM run dir>            # stored answers, no model call

A config with a `method` key is a `BaselineConfig`, any other an `llm.LlmConfig`. With a
`search` grid, every combination is fitted on baskets before VALIDATION_DATE and scored
(leave-one-out HR@10) on the baskets between VALIDATION_DATE and the test split, like the item
embedding; the best is refitted on every train basket and `search.json` keeps the trials.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from recommend import data
from recommend.cli import parser, utf8_console
from recommend.config import from_mapping, load_yaml
from recommend.evaluate import search, write_search
from recommend.llm import LlmConfig, rematch, run_llm
from recommend.models import EASE, CoOccurrence, Popularity
from recommend.runs import DATA_DIR, RUNS_DIR, new_run_dir, run_summary, write_config, write_json

METHODS = {Popularity.name: Popularity, CoOccurrence.name: CoOccurrence, EASE.name: EASE}


@dataclass
class BaselineConfig:
    name: str = "popularity"
    method: str = "popularity"  # a key of METHODS
    params: dict[str, Any] = field(default_factory=dict)  # constructor arguments of the method
    search: dict[str, list[Any]] | None = None  # {argument: [values]}, tried on validation
    data_dir: str = str(DATA_DIR)
    runs_dir: str = str(RUNS_DIR)

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {sorted(METHODS)}, got {self.method!r}")


def grid(search: dict[str, list[Any]], fixed: dict[str, Any]) -> list[dict[str, Any]]:
    """Return `fixed` with every combination of the search values.

    `alpha` varies for asymmetric weighting only: the other weightings ignore it.
    """
    keys = list(search)
    combos = [fixed | dict(zip(keys, v, strict=True)) for v in itertools.product(*search.values())]
    first_alpha = search.get("alpha", [None])[0]
    return [
        c
        for c in combos
        if c.get("weighting") == "asymmetric" or c.get("alpha", first_alpha) == first_alpha
    ]


def run_baseline(cfg: BaselineConfig) -> Path:
    """Search (if asked), fit and write a run directory; return its path."""
    run_dir = new_run_dir(cfg.runs_dir, cfg.name)
    frame = data.load_baskets(Path(cfg.data_dir))
    method = METHODS[cfg.method]
    params = dict(cfg.params)
    validation = None
    if cfg.search:
        n_items = len(data.load_catalogue(Path(cfg.data_dir)))
        combos = grid(cfg.search, params)
        trials, best = search(frame, n_items, combos, lambda p, baskets: method(**p).fit(baskets))
        params |= {k: best[k] for k in cfg.search}
        validation = {k: best[k] for k in ("hr10", "mrr10", "hr10_dense") if k in best}
        write_search(run_dir, trials, params)
    write_config(run_dir, asdict(cfg) | {"params": params})
    train, _ = data.split(frame)
    t0 = time.time()
    model = method(**params).fit(train)
    if isinstance(model, Popularity):
        write_json(run_dir / "popular.json", model.counts)
        n_params = None
    else:
        write_json(run_dir / "neighbors.json", model.neighbors)
        n_params = model.params
    summary = run_summary(cfg.name, model.name, time.time() - t0, n_params)
    if validation:
        summary["validation"] = validation
    write_json(run_dir / "summary.json", summary)
    print(f"done: {model.name} -> {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    utf8_console()
    p = parser(__doc__)
    p.add_argument("--config")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--resume", type=Path, default=None, help="LLM run dir to continue")
    p.add_argument("--rematch", type=Path, default=None, help="LLM run dir to match again")
    a = p.parse_args(argv)
    if a.rematch:
        if a.config or a.set or a.resume:
            p.error("--rematch takes the run's own config.yaml and no other option")
        rematch(a.rematch)
        return
    if not a.config:
        p.error("--config is required")
    raw = load_yaml(a.config, a.set)
    if "method" in raw:
        if a.resume:
            p.error("--resume only applies to an LLM run")
        run_baseline(from_mapping(BaselineConfig, raw))
    else:
        run_llm(from_mapping(LlmConfig, raw), a.resume)


if __name__ == "__main__":
    main()
