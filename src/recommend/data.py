"""Baskets from the UCI Online Retail II transactions (CC BY 4.0).

    recommend-data     # data/raw/*.xlsx -> data/baskets.parquet, catalogue.json, shop.json

A basket is one invoice: no cancellations (invoice starting with "C"), positive quantity and
price, real product codes only (five digits plus up to two letters, upper-cased so that
`85123a` and `85123A` are one product), one row per product. The catalogue is the products
seen in at least `min_baskets` train baskets (before SPLIT_DATE), so nothing about the test
months shapes it; baskets with fewer than `min_items` catalogue products are dropped. A
product's price is its median unit price over train rows; `shop.json` counts the train orders.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from recommend.cli import parser, utf8_console
from recommend.protocol import SPLIT_DATE
from recommend.runs import DATA_DIR, read_json

RAW_XLSX = "online_retail_II.xlsx"
RAW_PARQUET = "online_retail_II.parquet"
PRODUCT_CODE = re.compile(r"^\d{5}[A-Z]{0,2}$")
MIN_BASKETS = 20
MIN_ITEMS = 2

_CONTRACTION = re.compile("'[A-Z]+")  # You'Re -> You're, Nurse'S -> Nurse's
_UNITS = re.compile(r"(\d)(Cm|Mm|Ml|Kg)|(\d)(G)\b")  # 60Cm, 65Cmx65cm, 100G
_WORDS = {"Led": "LED", "Diy": "DIY", "Uk": "UK", "Usb": "USB", "Cd": "CD", "Dvd": "DVD"}


def load_raw(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """The two yearly sheets as one frame, cached as parquet after the first slow read."""
    raw = data_dir / "raw"
    cached = raw / RAW_PARQUET
    if cached.exists():
        return pd.read_parquet(cached)
    sheets = pd.read_excel(raw / RAW_XLSX, sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)
    for column in ("Invoice", "StockCode", "Description", "Country"):
        df[column] = df[column].astype(str)
    df.to_parquet(cached, index=False)
    return df


def clean_name(description: str) -> str:
    """Title case the way a shop would print it: `15cm`, `Nurse's`, `LED`, `T-Light`."""
    name = " ".join(description.split()).rstrip(".").strip().title()
    name = _CONTRACTION.sub(lambda m: m.group(0).lower(), name).replace(" ,", ",")
    name = _UNITS.sub(
        lambda m: (m.group(1) or m.group(3)) + (m.group(2) or m.group(4)).lower(), name
    )
    return " ".join(_WORDS.get(w, w) for w in name.split(" "))


def clean(
    df: pd.DataFrame, min_baskets: int = MIN_BASKETS, min_items: int = MIN_ITEMS
) -> tuple[pd.DataFrame, dict[str, str]]:
    """(one row per invoice and product, product names) after the rules in the module docstring."""
    df = df.assign(StockCode=df["StockCode"].str.upper())
    rows = df[
        ~df["Invoice"].str.startswith("C")
        & (df["Quantity"] > 0)
        & (df["Price"] > 0)
        & df["StockCode"].str.match(PRODUCT_CODE)
    ]
    rows = rows.drop_duplicates(["Invoice", "StockCode"])
    train = rows[rows["InvoiceDate"] < SPLIT_DATE]
    counts = train.groupby("StockCode")["Invoice"].nunique()
    rows = rows[rows["StockCode"].isin(counts[counts >= min_baskets].index)]
    sizes = rows.groupby("Invoice")["StockCode"].nunique()
    rows = rows[rows["Invoice"].isin(sizes[sizes >= min_items].index)]
    names = {
        str(code): clean_name(Counter(group["Description"]).most_common(1)[0][0])
        for code, group in rows.groupby("StockCode")
    }
    return rows, names


def baskets_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per basket: invoice, date, customer, sorted item codes."""
    grouped = rows.sort_values(["Invoice", "StockCode"]).groupby("Invoice")
    out = grouped.agg(
        date=("InvoiceDate", "min"),
        customer=("Customer ID", "first"),
        items=("StockCode", list),
    )
    return out.reset_index().rename(columns={"Invoice": "invoice"}).sort_values("date")


def build(
    data_dir: Path = DATA_DIR, min_baskets: int = MIN_BASKETS, min_items: int = MIN_ITEMS
) -> dict[str, int]:
    """Write baskets.parquet, catalogue.json and shop.json; return the counts."""
    rows, names = clean(load_raw(data_dir), min_baskets, min_items)
    baskets = baskets_frame(rows)
    baskets.to_parquet(data_dir / "baskets.parquet", index=False)
    train = baskets[baskets["date"] < SPLIT_DATE]
    train_counts = Counter(code for items in train["items"] for code in items)
    train_rows = rows[rows["InvoiceDate"] < SPLIT_DATE]
    prices = train_rows.groupby("StockCode")["Price"].median()
    catalogue = [
        {
            "id": code,
            "name": names[code],
            "baskets": train_counts[code],
            "price": round(float(prices[code]), 2),
        }
        for code in sorted(names)
    ]
    (data_dir / "catalogue.json").write_text(
        json.dumps(catalogue, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (data_dir / "shop.json").write_text(json.dumps({"orders": len(train)}) + "\n", encoding="utf-8")
    return {
        "baskets": len(baskets),
        "train": len(train),
        "test": len(baskets) - len(train),
        "products": len(catalogue),
    }


def load_baskets(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """The frame of `baskets_frame`, `items` as Python lists."""
    path = data_dir / "baskets.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `recommend-data` first")
    df = pd.read_parquet(path)
    df["items"] = df["items"].map(list)
    return df


def split(
    baskets: pd.DataFrame, at: datetime = SPLIT_DATE
) -> tuple[list[list[str]], list[list[str]]]:
    """(before, from) item lists split at a date; the default is the train/test split."""
    before = baskets["date"] < at
    return list(baskets.loc[before, "items"]), list(baskets.loc[~before, "items"])


def load_catalogue(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    """[{id, name, baskets, price}] sorted by id; the index of a product is its browser id."""
    catalogue: list[dict[str, Any]] = read_json(data_dir / "catalogue.json")
    return catalogue


def load_shop(data_dir: Path = DATA_DIR) -> dict[str, int]:
    """{"orders": train orders}, shown by the widget."""
    shop: dict[str, int] = read_json(data_dir / "shop.json")
    return shop


def main(argv: list[str] | None = None) -> None:
    utf8_console()
    p = parser(__doc__)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--min-baskets", type=int, default=MIN_BASKETS)
    p.add_argument("--min-items", type=int, default=MIN_ITEMS)
    a = p.parse_args(argv)
    info = build(a.data_dir, a.min_baskets, a.min_items)
    print(" ".join(f"{k}={v}" for k, v in info.items()))


if __name__ == "__main__":
    main()
