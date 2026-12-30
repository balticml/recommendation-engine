from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from recommend.baseline import BaselineConfig, run_baseline
from recommend.config import from_mapping
from recommend.evaluate import evaluate_run
from recommend.export import (
    FORMAT_VERSION,
    PREDICT,
    dequantise,
    export,
    latest_run,
    neighbors_run,
    quantise,
)
from recommend.runs import read_json, write_json
from recommend.train import TrainConfig, run


@dataclass
class Exported:
    model: dict[str, Any]
    catalogue: list[dict[str, Any]]
    fixtures: dict[str, Any]
    stats: dict[str, Any]


@pytest.fixture(scope="module")
def exported(module_data_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Exported:
    """The whole pipeline on the planted dataset: three baselines, item2vec, eval, export."""
    root = tmp_path_factory.mktemp("pipeline")
    data_dir = module_data_dir
    runs = root / "runs"
    dirs = {"data_dir": str(data_dir), "runs_dir": str(runs)}
    for method in ("popularity", "cooccurrence"):
        cfg = from_mapping(BaselineConfig, {"name": method, "method": method, **dirs})
        evaluate_run(run_baseline(cfg), data_dir)
    ease = from_mapping(
        BaselineConfig,
        {
            "name": "ease",
            "method": "ease",
            "params": {"neighbors": 4},
            "search": {"lam": [1.0, 100.0]},
            **dirs,
        },
    )
    evaluate_run(run_baseline(ease), data_dir)
    item2vec = TrainConfig(
        name="emb",
        dim=8,
        epochs=2,
        batch_size=64,
        search=True,
        grid_dim=[8],
        grid_epochs=[2],
        grid_learning_rate=[0.01],
        grid_negatives=[5],
        grid_subsample=[0.0],
        data_dir=str(data_dir),
        runs_dir=str(runs),
    )
    emb = run(item2vec)
    evaluate_run(emb, data_dir)
    out = root / "artifacts" / "shop"
    stats = export(emb, out, data_dir=data_dir, runs_dir=runs, fixtures_dir=root / "fixtures")
    return Exported(
        model=read_json(out / "model.json"),
        catalogue=read_json(out / "catalogue.json"),
        fixtures=read_json(root / "fixtures" / "recommend.json"),
        stats=stats,
    )


def test_model_json_has_every_part_the_widget_reads(exported: Exported) -> None:
    assert set(exported.model) == {
        "version",
        "popular",
        "neighbors",
        "neighbors_method",
        "embedding",
        "map",
        "metrics",
        "shop",
        "test_baskets",
    }
    assert exported.model["version"] == FORMAT_VERSION
    assert exported.model["shop"] == {"orders": 300}


def test_every_item_is_a_catalogue_index(exported: Exported) -> None:
    n = len(exported.catalogue)
    model = exported.model
    assert all(0 <= i < n for i in model["popular"])
    assert all(0 <= int(i) < n for i in model["neighbors"])
    assert all(0 <= j < n for row in model["neighbors"].values() for j, _ in row)
    assert len(model["embedding"]["q"]) == n
    assert len(model["map"]["q"]) == n


def test_neighbour_weights_are_integers(exported: Exported) -> None:
    weights = [w for row in exported.model["neighbors"].values() for _, w in row]
    assert all(isinstance(w, int) for w in weights)


def test_bought_together_names_the_shipped_neighbour_method(exported: Exported) -> None:
    assert exported.model["neighbors_method"] in ("cooccurrence", "ease")


def test_metrics_cover_every_evaluated_run(exported: Exported) -> None:
    metrics = exported.model["metrics"]
    assert set(metrics) == {"popularity", "cooccurrence", "ease", "emb"}
    assert set(metrics["emb"]) == {"hr10", "mrr10", "coverage10", "n", "model"}


def test_real_orders_keep_their_split_and_have_three_to_eight_items(exported: Exported) -> None:
    for order in exported.model["test_baskets"]:
        assert set(order) == {"items", "hidden"}
        assert order["hidden"] not in order["items"]
        assert 3 <= len(order["items"]) + 1 <= 8


def test_fixtures_are_the_reference_ranking_of_each_method(exported: Exported) -> None:
    cases = exported.fixtures["cases"]
    assert cases
    for case in cases:
        for name, predict in PREDICT.items():
            expected = case["expected"][name]
            assert predict(exported.model, case["items"]) == expected
            assert not set(expected) & set(case["items"])


def test_export_json_records_counts_and_sizes(exported: Exported) -> None:
    assert exported.stats["items"] == len(exported.catalogue)
    assert exported.stats["embedding_dim"] == 8
    assert set(exported.stats["size_kb"]) == {
        "catalogue.json",
        "model.json",
        "neighbors",
        "embedding",
        "map",
    }


def test_quantised_vectors_are_within_one_step_of_the_original() -> None:
    vectors = np.random.default_rng(0).normal(size=(5, 16))
    q, scales = quantise(vectors)
    assert np.abs(np.asarray(q)).max() == 127
    step = np.asarray(scales)[:, None]
    assert np.all(np.abs(dequantise(q, scales) - vectors) <= step / 2 + 1e-6)


def test_a_zero_vector_quantises_to_zeros() -> None:
    q, _ = quantise(np.zeros((1, 4)))
    assert q == [[0, 0, 0, 0]]


def fake_run(runs: Path, name: str, validation: float | None) -> Path:
    summary: dict[str, Any] = {"name": name, "model": name, "seconds": 1.0, "params": 1}
    if validation is not None:
        summary["validation"] = {"hr10": validation}
    run_dir = runs / f"20260101-000000-{name}"
    write_json(run_dir / "summary.json", summary)
    return run_dir


def test_the_neighbour_run_with_the_higher_validation_score_is_shipped(tmp_path: Path) -> None:
    fake_run(tmp_path, "cooccurrence", 0.25)
    ease = fake_run(tmp_path, "ease", 0.34)
    assert neighbors_run(tmp_path) == ease


def test_a_neighbour_run_without_validation_counts_as_zero(tmp_path: Path) -> None:
    fake_run(tmp_path, "cooccurrence", None)
    ease = fake_run(tmp_path, "ease", 0.01)
    assert neighbors_run(tmp_path) == ease


def test_a_missing_run_is_an_error_that_names_it(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="'popularity'"):
        latest_run(tmp_path, "popularity")
