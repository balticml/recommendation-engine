from pathlib import Path
from typing import Any

import pytest

from recommend import data, evaluate
from recommend.baseline import BaselineConfig, run_baseline
from recommend.evaluate import holdouts, score, search
from recommend.models import Basket, CoOccurrence
from recommend.protocol import SPLIT_DATE, VALIDATION_DATE
from recommend.runs import read_json


def test_score_counts_hits_reciprocal_ranks_and_coverage() -> None:
    ranked = [["a", "b", "c"], ["x", "y"], ["q"] * 10]
    s = score(ranked, hidden=["b", "z", "q"], n_items=10)
    assert s == {
        "hr10": round(2 / 3, 4),
        "mrr10": round((1 / 2 + 0 + 1) / 3, 4),
        "coverage10": round(6 / 10, 4),
        "n": 3,
    }


def test_score_looks_at_the_top_ten_only() -> None:
    ranked = [[str(n) for n in range(11)]]
    assert score(ranked, hidden=["10"], n_items=11)["hr10"] == 0.0


def test_score_of_no_cases_is_zero_not_an_error() -> None:
    assert score([], [], n_items=0) == {"hr10": 0.0, "mrr10": 0.0, "coverage10": 0.0, "n": 0}


def test_holdouts_hide_one_item_of_every_basket_with_three_or_more() -> None:
    baskets = [["a", "b"], ["a", "b", "c"], ["d", "e", "f", "g"]]
    cases = holdouts(baskets)
    assert len(cases) == 2
    for (visible, hidden), basket in zip(cases, baskets[1:], strict=True):
        assert sorted([*visible, hidden]) == basket


def test_holdouts_hide_the_same_items_on_every_call(later_baskets: list[Basket]) -> None:
    assert holdouts(later_baskets) == holdouts(later_baskets)


def test_search_scores_every_combination_and_returns_the_best(data_dir: Path) -> None:
    frame = data.load_baskets(data_dir)
    combos = [{"neighbors": 1}, {"neighbors": 5}]
    trials, best = search(frame, 30, combos, lambda p, b: CoOccurrence(**p).fit(b))
    assert [t["neighbors"] for t in trials] == [1, 5]
    assert best == max(trials, key=lambda t: (t["hr10"], t["mrr10"]))
    assert {"hr10", "mrr10", "coverage10", "n", "seconds"} <= set(best)


def test_search_fits_before_the_validation_date_and_never_sees_a_test_basket(
    data_dir: Path,
) -> None:
    frame = data.load_baskets(data_dir)
    fitted_on: list[list[Basket]] = []

    def fit(params: dict[str, Any], baskets: list[Basket]) -> CoOccurrence:
        fitted_on.append(baskets)
        return CoOccurrence(**params).fit(baskets)

    trials, _ = search(frame, 30, [{"neighbors": 5}], fit)
    before_validation = int((frame["date"] < VALIDATION_DATE).sum())
    validation = frame[(frame["date"] >= VALIDATION_DATE) & (frame["date"] < SPLIT_DATE)]
    assert fitted_on == [list(frame["items"].iloc[:before_validation])]
    assert trials[0]["n"] == len(holdouts(list(validation["items"])))


def test_evaluate_run_writes_eval_json(data_dir: Path, tmp_path: Path) -> None:
    cfg = BaselineConfig(method="popularity", data_dir=str(data_dir), runs_dir=str(tmp_path))
    run_dir = run_baseline(cfg)
    result = evaluate.evaluate_run(run_dir, data_dir)
    assert set(result) == {"run", "model", "hr10", "mrr10", "coverage10", "n", "n_test"}
    assert result["n"] == result["n_test"] > 0
    assert read_json(run_dir / "eval.json") == result


def test_eval_command_needs_a_run_or_all() -> None:
    with pytest.raises(SystemExit):
        evaluate.main([])
