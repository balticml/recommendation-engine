import numpy as np
import pytest

from recommend.models import (
    EASE,
    Basket,
    CoOccurrence,
    ItemEmbedding,
    Popularity,
    Recipe,
    embedding_rank,
    sum_neighbors,
    top_k,
)


def ids(ranked: list[tuple[str, float]]) -> list[str]:
    return [i for i, _ in ranked]


def test_top_k_orders_by_score_then_id_and_skips_excluded() -> None:
    scores = {"b": 1.0, "a": 1.0, "c": 3.0, "d": 2.0}
    assert top_k(scores, 3, exclude={"d"}) == [("c", 3.0), ("a", 1.0), ("b", 1.0)]


def test_sum_neighbors_adds_each_basket_items_weights() -> None:
    neighbors = {"x": [("p", 0.5), ("q", 0.2)], "y": [("q", 0.4), ("x", 0.9)]}
    assert sum_neighbors(neighbors, ["x", "y"], 5) == [("q", pytest.approx(0.6)), ("p", 0.5)]


def test_sum_neighbors_of_unknown_items_is_empty() -> None:
    assert sum_neighbors({"x": [("p", 0.5)]}, ["unknown"], 5) == []


def test_embedding_rank_prefers_the_closest_direction() -> None:
    vectors = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    assert ids(embedding_rank(["a", "b", "c"], vectors, ["a"], 2)) == ["b", "c"]


def test_embedding_rank_without_known_items_is_empty() -> None:
    assert embedding_rank(["a"], np.ones((1, 2)), ["unknown"], 3) == []


def test_popularity_ranks_by_basket_count_and_skips_the_basket() -> None:
    model = Popularity().fit([["a", "b"], ["a", "c"], ["a", "b"], ["d"]])
    assert model.recommend(["a"], 3) == [("b", 2.0), ("c", 1.0), ("d", 1.0)]


def test_cooccurrence_ranks_the_planted_partner_first(
    train: list[Basket], pairs: list[tuple[str, str]]
) -> None:
    model = CoOccurrence(neighbors=5).fit(train)
    for a, b in pairs:
        assert ids(model.recommend([a], 1)) == [b]


def test_cooccurrence_keeps_at_most_the_requested_neighbours(train: list[Basket]) -> None:
    model = CoOccurrence(neighbors=3).fit(train)
    assert max(len(row) for row in model.neighbors.values()) == 3
    assert model.params == sum(len(row) for row in model.neighbors.values())


def test_asymmetric_weighting_at_alpha_one_half_is_cosine(train: list[Basket]) -> None:
    cosine = CoOccurrence(neighbors=5).fit(train)
    asymmetric = CoOccurrence(neighbors=5, weighting="asymmetric", alpha=0.5).fit(train)
    assert asymmetric.neighbors == cosine.neighbors


def test_jaccard_scores_lie_in_the_unit_interval(train: list[Basket]) -> None:
    model = CoOccurrence(neighbors=5, weighting="jaccard").fit(train)
    assert all(0 < s <= 1 for row in model.neighbors.values() for _, s in row)


def test_unknown_weighting_is_rejected() -> None:
    with pytest.raises(ValueError, match="weighting must be one of"):
        CoOccurrence(weighting="dice")  # type: ignore[arg-type]


def test_ease_ranks_the_planted_partner_first_truncated_or_not(
    train: list[Basket], pairs: list[tuple[str, str]]
) -> None:
    model = EASE(lam=1.0, neighbors=4).fit(train)
    for a, b in pairs:
        assert ids(model.recommend([a], 1)) == [b]
        assert ids(model.recommend_dense([a], 1)) == [b]


def test_ease_never_recommends_an_item_for_itself(train: list[Basket]) -> None:
    model = EASE(lam=1.0, neighbors=4).fit(train)
    assert np.allclose(np.diag(model.weights), 0.0)
    assert all(item not in ids(row) for item, row in model.neighbors.items())


def test_ease_keeps_the_largest_weights_by_magnitude_negative_included(
    train: list[Basket],
) -> None:
    model = EASE(lam=1.0, neighbors=4).fit(train)
    item = model.ids[0]
    row = model.weights[0]
    kept = {model.ids[j] for j in np.argsort(-np.abs(row))[:4]}
    assert set(ids(model.neighbors[item])) == kept
    assert any(s < 0 for row in model.neighbors.values() for _, s in row)


def test_neighbor_model_round_trips_through_json_shaped_lists(train: list[Basket]) -> None:
    fitted = EASE(lam=1.0, neighbors=4).fit(train)
    as_json = {item: [[o, s] for o, s in row] for item, row in fitted.neighbors.items()}
    loaded = EASE().load(as_json)
    assert loaded.recommend(train[0], 5) == fitted.recommend(train[0], 5)


def test_item2vec_learns_one_vector_per_item_and_skips_the_basket(
    train: list[Basket], pairs: list[tuple[str, str]]
) -> None:
    recipe = Recipe(dim=8, epochs=3, batch_size=64, subsample=1e-3)
    model = ItemEmbedding(recipe, seed=1).fit(train)
    assert model.vectors.shape == (len(model.ids), 8)
    assert model.params == 2 * len(model.ids) * 8
    a = pairs[0][0]
    ranked = model.recommend([a], 3)
    assert len(ranked) == 3
    assert a not in ids(ranked)


def test_item2vec_loaded_from_vectors_ranks_like_the_fitted_model(train: list[Basket]) -> None:
    fitted = ItemEmbedding(Recipe(dim=8, epochs=1, batch_size=64), seed=1).fit(train)
    loaded = ItemEmbedding().load(fitted.ids, fitted.vectors)
    assert loaded.recommend(train[0], 5) == fitted.recommend(train[0], 5)
