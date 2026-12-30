from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from recommend import data
from recommend.protocol import SPLIT_DATE

COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price"]
JAN = datetime(2010, 1, 1)
NOV = datetime(2011, 11, 1)  # after the train/test split
ROWS = [
    ("489434", "85048", "15CM  christmas glass ball", 12, JAN, 6.95),
    ("489434", "79323p", "PINK CHERRY LIGHTS", 12, JAN, 6.75),
    ("489434", "79323P", "PINK CHERRY LIGHTS", 1, JAN, 6.75),  # same product, other case
    ("489434", "POST", "POSTAGE", 1, JAN, 18.0),  # not a product
    ("C489435", "85048", "15CM CHRISTMAS GLASS BALL", -12, JAN, 6.95),  # cancellation
    ("489436", "85048", "15CM CHRISTMAS GLASS BALL", 0, JAN, 6.95),  # quantity 0
    ("489437", "85048", "15CM CHRISTMAS GLASS BALL", 2, JAN, 0.0),  # free of charge
    ("489438", "85048", "15CM CHRISTMAS GLASS BALL", 2, JAN, 6.95),  # one product only
    ("489439", "85048", "15CM CHRISTMAS GLASS BALL", 2, JAN, 6.95),
    ("489439", "79323P", "PINK CHERRY LIGHTS", 2, JAN, 6.75),
    ("600001", "85048", "15CM CHRISTMAS GLASS BALL", 2, NOV, 6.95),
    ("600001", "22222", "NURSE'S BAG SOFT TOY", 2, NOV, 6.95),  # sold in the test months only
]


def raw_frame() -> pd.DataFrame:
    df = pd.DataFrame(ROWS, columns=COLUMNS)
    df["Customer ID"] = 13085.0
    df["Country"] = "United Kingdom"
    return df


def test_clean_keeps_real_paid_products_of_baskets_with_two_or_more() -> None:
    rows, names = data.clean(raw_frame(), min_baskets=2, min_items=2)
    assert sorted(rows["Invoice"].unique()) == ["489434", "489439"]
    assert len(rows) == 4  # the case duplicate is one product, POST is not a product
    assert names == {"85048": "15cm Christmas Glass Ball", "79323P": "Pink Cherry Lights"}


def test_the_catalogue_is_decided_by_train_baskets_only() -> None:
    rows, names = data.clean(raw_frame(), min_baskets=2, min_items=2)
    assert "22222" not in names  # bought only after SPLIT_DATE
    assert "600001" not in set(rows["Invoice"])  # one catalogue product left: too small


def test_build_writes_median_train_prices_and_the_train_order_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data, "load_raw", lambda _: raw_frame())
    counts = data.build(tmp_path, min_baskets=2, min_items=2)
    assert counts == {"baskets": 2, "train": 2, "test": 0, "products": 2}
    catalogue = {c["id"]: c for c in data.load_catalogue(tmp_path)}
    assert catalogue["85048"]["price"] == 6.95
    assert catalogue["79323P"]["price"] == 6.75
    assert data.load_shop(tmp_path) == {"orders": 2}


@pytest.mark.parametrize(
    ("raw", "clean"),
    (
        ("NURSE'S BAG SOFT TOY", "Nurse's Bag Soft Toy"),
        ("YOU'RE CONFUSING ME METAL SIGN", "You're Confusing Me Metal Sign"),
        ("KEY FOB , SHED", "Key Fob, Shed"),
        ("LUNCH BAG  BLACK SKULL.", "Lunch Bag Black Skull"),
        ("RED TOADSTOOL LED NIGHT LIGHT", "Red Toadstool LED Night Light"),
        ("GREEN GOOSE FEATHER TREE 60CM", "Green Goose Feather Tree 60cm"),
        ("WHITE HANGING HEART T-LIGHT HOLDER", "White Hanging Heart T-Light Holder"),
    ),
)
def test_clean_name_prints_names_the_way_a_shop_would(raw: str, clean: str) -> None:
    assert data.clean_name(raw) == clean


def test_baskets_hold_sorted_codes_in_date_order() -> None:
    rows, _ = data.clean(raw_frame(), min_baskets=2, min_items=2)
    baskets = data.baskets_frame(rows)
    assert baskets["items"].tolist() == [["79323P", "85048"], ["79323P", "85048"]]
    assert baskets["date"].is_monotonic_increasing


def test_split_puts_every_basket_before_the_date_in_train(data_dir: Path) -> None:
    baskets = data.load_baskets(data_dir)
    train, later = data.split(baskets)
    assert len(train) == int((baskets["date"] < SPLIT_DATE).sum())
    assert len(train) + len(later) == len(baskets)
    assert train[0] == baskets["items"].iloc[0]


def test_load_baskets_without_the_parquet_says_which_command_to_run(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="recommend-data"):
        data.load_baskets(tmp_path)
