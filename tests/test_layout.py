import numpy as np

from recommend import layout

GROUPS = ["Doormat", "Bunting", "Metal Sign"]


def planted(n_per_group: int = 12, dim: int = 8, seed: int = 0) -> tuple[np.ndarray, list[str]]:
    """Three tight groups of vectors; most names in a group share the group's word."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(3, dim)) * 5
    fillers = ["Metal Jar", "Shop Sign", "Large Jar"]  # "metal" and "sign" alone are not unique
    vectors, names = [], []
    for g, word in enumerate(GROUPS):
        for k in range(n_per_group):
            vectors.append(centres[g] + rng.normal(size=dim) * 0.1)
            names.append(f"{word} Red No {k}" if k % 4 else f"{fillers[g]} {k}")
    return np.asarray(vectors, dtype=np.float32), names


def test_coordinates_are_centred_and_scaled_to_the_unit_cube() -> None:
    vectors, _ = planted()
    xyz = layout.coordinates(vectors)
    assert xyz.shape == (len(vectors), 3)
    assert np.isclose(np.abs(xyz).max(), 1.0)
    assert np.allclose(xyz.max(0) + xyz.min(0), 0, atol=1e-9)


def test_coordinates_vary_most_along_x_and_least_along_y() -> None:
    # principal axes order the variance; the range along an axis can come out in any order
    variance = layout.coordinates(planted()[0]).var(axis=0)
    assert variance[0] >= variance[2] >= variance[1]


def test_coordinates_are_the_same_on_every_run() -> None:
    vectors, _ = planted()
    assert np.array_equal(layout.coordinates(vectors), layout.coordinates(vectors))


def test_terms_drop_sizes_colours_numbers_and_short_words() -> None:
    assert layout.terms("SET OF 3 Red Lunch Bag 60cm") == {"lunch", "bag", "lunch bag"}


def test_each_planted_group_is_named_once() -> None:
    vectors, names = planted()
    labels = layout.region_labels(names, layout.regions(vectors, k=3))
    assert sorted(labels.values()) == sorted(GROUPS)


def test_top_limits_the_number_of_labels() -> None:
    vectors, names = planted()
    assignment = layout.regions(vectors, k=3)
    assert len(layout.region_labels(names, assignment, top=2)) == 2


def test_regions_that_mix_everything_get_no_label() -> None:
    _, names = planted()
    mixed = np.arange(len(names)) % 3
    assert layout.region_labels(names, mixed, min_share=0.5) == {}


def test_product_map_is_int8_coordinates_and_labelled_clusters() -> None:
    vectors, names = planted()
    product_map = layout.product_map(vectors, names)
    assert set(product_map) == {"q", "clusters"}
    q = np.asarray(product_map["q"])
    assert q.shape == (len(names), 3)
    assert np.abs(q).max() == 127
    for cluster in product_map["clusters"]:
        assert set(cluster) == {"label", "center", "n"}
        assert max(map(abs, cluster["center"])) <= 127
    assert sum(c["n"] for c in product_map["clusters"]) <= len(names)
