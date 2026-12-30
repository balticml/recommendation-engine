"""Leave-one-out on the test baskets: hide one item, rank with the rest, look for it in the top 10.

    recommend-eval --run runs/<dir>
    recommend-eval --all

Every run dir holds what its method needs: `popular.json` (popularity), `neighbors.json`
(co-occurrence, EASE), `embedding.npy` + `ids.json` (item2vec) or `predictions.jsonl` (the LLM: its
own sample of cases, the hidden item recorded per row). The hidden items come from one seeded
draw (HOLDOUT_SEED), so every method is asked the same question. Writes `<run>/eval.json`:
{"run", "model", "hr10", "mrr10", "coverage10", "n", "n_test"}.

The same test tunes the methods: `search` fits every combination on the train baskets before
VALIDATION_DATE and scores it on the rest of train.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from recommend import data
from recommend.cli import parser, utf8_console
from recommend.models import (
    EASE,
    Basket,
    CoOccurrence,
    ItemEmbedding,
    Popularity,
    Ranked,
    Recommender,
)
from recommend.protocol import HOLDOUT_SEED, SPLIT_DATE, TOP_K, VALIDATION_DATE
from recommend.runs import DATA_DIR, RUNS_DIR, read_json, read_jsonl, write_json

MIN_HOLDOUT_ITEMS = 3  # a test basket keeps at least two visible items besides the hidden one

Case = tuple[Basket, str]  # (visible items, hidden item)
Scores = dict[str, Any]  # hr10, mrr10, coverage10, n


def holdouts(test: list[Basket]) -> list[Case]:
    """Hide one seeded random item of every basket with at least MIN_HOLDOUT_ITEMS items."""
    rng = random.Random(HOLDOUT_SEED)
    out = []
    for items in test:
        if len(items) < MIN_HOLDOUT_ITEMS:
            continue
        hidden = items[rng.randrange(len(items))]
        out.append(([i for i in items if i != hidden], hidden))
    return out


def score(ranked_lists: list[list[str]], hidden: list[str], n_items: int) -> Scores:
    """HR@10, MRR@10 and catalogue coverage@10 of ranked lists against the hidden items."""
    hits, rr, seen = 0, 0.0, set()
    for ranked, target in zip(ranked_lists, hidden, strict=True):
        top = ranked[:TOP_K]
        seen.update(top)
        if target in top:
            hits += 1
            rr += 1.0 / (top.index(target) + 1)
    n = len(hidden)
    return {
        "hr10": round(hits / n, 4) if n else 0.0,
        "mrr10": round(rr / n, 4) if n else 0.0,
        "coverage10": round(len(seen) / n_items, 4) if n_items else 0.0,
        "n": n,
    }


def score_cases(
    recommend: Callable[[Basket, int], Ranked], cases: list[Case], n_items: int
) -> Scores:
    """Rank every case's visible items with `recommend` and score the result."""
    ranked = [[i for i, _ in recommend(visible, TOP_K)] for visible, _ in cases]
    return score(ranked, [h for _, h in cases], n_items)


def search(
    frame: pd.DataFrame,
    n_items: int,
    combos: list[dict[str, Any]],
    fit: Callable[[dict[str, Any], list[Basket]], Recommender],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fit every combination before VALIDATION_DATE and score it on the rest of train.

    Returns the trials and the best of them by HR@10, then MRR@10. An EASE trial also records
    the HR@10 of its untruncated weights (`hr10_dense`).
    """
    fit_part, val_part = data.split(frame[frame["date"] < SPLIT_DATE], VALIDATION_DATE)
    cases = holdouts(val_part)
    trials = []
    for combo in combos:
        t0 = time.time()
        model = fit(combo, fit_part)
        trial = {**combo, **score_cases(model.recommend, cases, n_items)}
        trial["seconds"] = round(time.time() - t0, 1)
        if isinstance(model, EASE):
            trial["hr10_dense"] = score_cases(model.recommend_dense, cases, n_items)["hr10"]
        trials.append(trial)
        line = " ".join(f"{k} {v}" for k, v in combo.items())
        print(f"  {line}: hr10 {trial['hr10']:.3f}")
    return trials, max(trials, key=lambda t: (t["hr10"], t["mrr10"]))


def write_search(run_dir: Path, trials: list[dict[str, Any]], chosen: dict[str, Any]) -> None:
    """Write `search.json`: the validation date, every trial and the settings chosen."""
    write_json(
        run_dir / "search.json",
        {"validation_date": VALIDATION_DATE.date().isoformat(), "trials": trials, "chosen": chosen},
    )


def load_model(run_dir: Path, model_name: str) -> Recommender:
    """Load the model a run directory holds, by the model name in its `summary.json`."""
    if model_name == Popularity.name:
        return Popularity().load(read_json(run_dir / "popular.json"))
    if model_name == CoOccurrence.name:
        return CoOccurrence().load(read_json(run_dir / "neighbors.json"))
    if model_name == EASE.name:
        return EASE().load(read_json(run_dir / "neighbors.json"))
    if model_name == ItemEmbedding.name:
        return ItemEmbedding().load(
            read_json(run_dir / "ids.json"), np.load(run_dir / "embedding.npy")
        )
    raise ValueError(f"no model loader for {model_name!r}")


def evaluate_run(run_dir: Path, data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Score a run on the test holdouts (an LLM run on its own sample); write `eval.json`."""
    model_name = read_json(run_dir / "summary.json")["model"]
    n_items = len(data.load_catalogue(data_dir))
    _, test = data.split(data.load_baskets(data_dir))
    cases = holdouts(test)
    predictions = run_dir / "predictions.jsonl"
    if predictions.exists():
        rows = read_jsonl(predictions)
        result = score([r["ranked"] for r in rows], [r["hidden"] for r in rows], n_items)
    else:
        result = score_cases(load_model(run_dir, model_name).recommend, cases, n_items)
    result = {"run": run_dir.name, "model": model_name, **result, "n_test": len(cases)}
    write_json(run_dir / "eval.json", result)
    return result


def format_row(r: dict[str, Any]) -> str:
    return (
        f"{r['model']:<24} HR@10 {r['hr10']:.3f}  MRR@10 {r['mrr10']:.3f}"
        f"  coverage {r['coverage10']:.3f}  n {r['n']}"
    )


def main(argv: list[str] | None = None) -> None:
    utf8_console()
    p = parser(__doc__)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--run", type=Path)
    which.add_argument("--all", action="store_true", help="every run dir with a summary.json")
    p.add_argument("--runs", type=Path, default=RUNS_DIR, help="where --all looks")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    a = p.parse_args(argv)
    runs = (
        sorted(d for d in a.runs.iterdir() if (d / "summary.json").exists()) if a.all else [a.run]
    )
    for run_dir in runs:
        print(format_row(evaluate_run(run_dir, a.data_dir)))


if __name__ == "__main__":
    main()
