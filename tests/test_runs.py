import re
import time
from pathlib import Path

import pytest

from recommend.runs import (
    new_run_dir,
    read_config,
    read_json,
    read_jsonl,
    run_summary,
    write_config,
    write_json,
)


def test_a_run_dir_is_named_timestamp_dash_name(tmp_path: Path) -> None:
    run = new_run_dir(tmp_path / "runs", "ease")
    assert run.is_dir()
    assert re.fullmatch(r"\d{8}-\d{6}-ease", run.name)


def test_an_existing_run_dir_is_never_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(time, "strftime", lambda _: "20261105-120000")
    new_run_dir(tmp_path, "x")
    with pytest.raises(FileExistsError):
        new_run_dir(tmp_path, "x")


def test_json_round_trips_with_product_names_unescaped(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "out.json"
    write_json(path, {"name": "Café Set × 3"})
    assert read_json(path) == {"name": "Café Set × 3"}
    assert "Café Set × 3" in path.read_text(encoding="utf-8")


def test_jsonl_skips_empty_lines(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"case": 1}\n\n{"case": 2}\n', encoding="utf-8")
    assert read_jsonl(path) == [{"case": 1}, {"case": 2}]


def test_summary_rounds_seconds() -> None:
    assert run_summary("a", "ease", 2.345, 10) == {
        "name": "a",
        "model": "ease",
        "seconds": 2.3,
        "params": 10,
    }


def test_a_run_config_round_trips(tmp_path: Path) -> None:
    write_config(tmp_path, {"name": "ease", "params": {"lam": 10.0}})
    assert read_config(tmp_path) == {"name": "ease", "params": {"lam": 10.0}}
