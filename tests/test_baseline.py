from pathlib import Path

import pytest

from recommend.baseline import BaselineConfig, grid, main, run_baseline
from recommend.runs import read_json


def test_grid_varies_alpha_only_for_asymmetric_weighting() -> None:
    combos = grid({"weighting": ["cosine", "asymmetric"], "alpha": [0.5, 0.3]}, {})
    assert combos == [
        {"weighting": "cosine", "alpha": 0.5},
        {"weighting": "asymmetric", "alpha": 0.5},
        {"weighting": "asymmetric", "alpha": 0.3},
    ]


def test_grid_varies_alpha_when_the_fixed_weighting_is_asymmetric() -> None:
    fixed = {"weighting": "asymmetric"}
    assert grid({"alpha": [0.5, 0.3]}, fixed) == [fixed | {"alpha": 0.5}, fixed | {"alpha": 0.3}]


def test_grid_without_alpha_is_the_full_product() -> None:
    assert grid({"lam": [1, 2], "neighbors": [3]}, {}) == [
        {"lam": 1, "neighbors": 3},
        {"lam": 2, "neighbors": 3},
    ]


def test_unknown_method_is_rejected() -> None:
    with pytest.raises(ValueError, match="method must be one of"):
        BaselineConfig(method="svd")


def test_search_writes_the_trials_and_refits_the_chosen_settings(
    data_dir: Path, tmp_path: Path
) -> None:
    cfg = BaselineConfig(
        name="ease",
        method="ease",
        params={"neighbors": 4},
        search={"lam": [1.0, 100.0]},
        data_dir=str(data_dir),
        runs_dir=str(tmp_path),
    )
    run_dir = run_baseline(cfg)
    chosen = read_json(run_dir / "search.json")["chosen"]
    assert chosen["neighbors"] == 4
    assert chosen["lam"] in (1.0, 100.0)
    assert set(read_json(run_dir / "summary.json")["validation"]) == {"hr10", "mrr10", "hr10_dense"}
    assert cfg.params == {"neighbors": 4}  # the config passed in is left as it was
    assert (run_dir / "neighbors.json").exists()


def test_popularity_run_writes_counts_and_no_params(data_dir: Path, tmp_path: Path) -> None:
    cfg = BaselineConfig(data_dir=str(data_dir), runs_dir=str(tmp_path))
    run_dir = run_baseline(cfg)
    assert sum(read_json(run_dir / "popular.json").values()) > 0
    summary = read_json(run_dir / "summary.json")
    assert set(summary) == {"name", "model", "seconds", "params"}
    assert summary["params"] is None


def test_rematch_takes_no_other_option(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--rematch", str(tmp_path), "--config", "configs/smoke.yaml"])


def test_a_run_needs_a_config() -> None:
    with pytest.raises(SystemExit):
        main([])
