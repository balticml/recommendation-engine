"""A tiny basket dataset with a planted structure: fifteen pairs of items bought together."""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from recommend import data
from recommend.models import Basket

ITEMS = [f"{10000 + n}" for n in range(30)]
PAIRS = [(ITEMS[2 * n], ITEMS[2 * n + 1]) for n in range(15)]
N_BASKETS = 300  # one a day from 2011-01-01; the last 27 fall after the test split


def make_baskets(n: int = N_BASKETS, seed: int = 0) -> list[tuple[datetime, Basket]]:
    """Every basket holds one planted pair plus one to three random items."""
    rng = random.Random(seed)
    start = datetime(2011, 1, 1)
    out = []
    for day in range(n):
        a, b = rng.choice(PAIRS)
        extra = rng.sample(ITEMS, rng.randint(1, 3))
        out.append((start + timedelta(days=day), sorted({a, b, *extra})))
    return out


def write_dataset(directory: Path) -> Path:
    """Write baskets.parquet, catalogue.json and shop.json as `recommend-data` would."""
    baskets = make_baskets()
    frame = pd.DataFrame(
        {
            "invoice": [str(500000 + k) for k in range(len(baskets))],
            "date": [d for d, _ in baskets],
            "customer": [1000.0 + k % 7 for k in range(len(baskets))],
            "items": [items for _, items in baskets],
        }
    )
    frame.to_parquet(directory / "baskets.parquet", index=False)
    catalogue = [
        {"id": i, "name": f"Item {i}", "baskets": 10, "price": 1.25 + n}
        for n, i in enumerate(ITEMS)
    ]
    (directory / "catalogue.json").write_text(json.dumps(catalogue), encoding="utf-8")
    (directory / "shop.json").write_text(json.dumps({"orders": len(baskets)}), encoding="utf-8")
    return directory


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return write_dataset(tmp_path)


@pytest.fixture(scope="module")
def module_data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The same dataset, shared by the tests of one module."""
    return write_dataset(tmp_path_factory.mktemp("data"))


@pytest.fixture
def train(data_dir: Path) -> list[Basket]:
    baskets, _ = data.split(data.load_baskets(data_dir))
    return baskets


@pytest.fixture
def later_baskets(data_dir: Path) -> list[Basket]:
    """The baskets after the train/test split."""
    _, baskets = data.split(data.load_baskets(data_dir))
    return baskets


@pytest.fixture
def pairs() -> list[tuple[str, str]]:
    return PAIRS
