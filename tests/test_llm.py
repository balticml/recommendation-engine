import json
from pathlib import Path
from typing import Any

import pytest

from recommend import data, llm
from recommend.evaluate import holdouts
from recommend.llm import (
    LlmConfig,
    Matched,
    build_prompt,
    judge,
    llm_sample,
    match_answers,
    names_index,
    normalise,
    rematch,
    run_llm,
)
from recommend.models import Basket
from recommend.protocol import SPLIT_DATE
from recommend.runs import read_json, read_jsonl

BY_NAME = names_index(
    [
        {"id": "20725", "name": "Lunch Bag Red Retrospot"},
        {"id": "21931", "name": "Jumbo Bag Pink Polkadot"},
        {"id": "47566", "name": "Party Bunting"},
        {"id": "47566B", "name": "Party Bunting"},  # two products printed under one name
    ]
)


def ranked(text: str, visible: Basket | None = None, hidden: str = "") -> list[str]:
    result: list[str] = judge(text, visible or [], hidden, BY_NAME, 0.85)["ranked"]
    return result


def test_normalise_ignores_case_punctuation_and_spacing() -> None:
    assert normalise("  Party-Bunting!  (Pink)") == "party bunting pink"


def test_names_index_keeps_every_product_of_a_shared_name() -> None:
    assert BY_NAME["party bunting"] == ["47566", "47566B"]


def test_answers_match_by_exact_name_after_list_marks() -> None:
    assert ranked("1. Lunch bag red retrospot\n- Party Bunting\n") == ["20725", "47566"]


def test_answers_match_a_close_spelling() -> None:
    assert ranked("* Jumbo Bag Pink Polka Dot") == ["21931"]


def test_unmatched_and_duplicate_lines_are_counted_apart() -> None:
    text = "A Boat\n\nparty bunting\nParty Bunting!\n---"
    assert match_answers(text, BY_NAME, 0.85) == Matched(["party bunting"], 2, 1)


def test_a_product_already_in_the_basket_is_dropped_and_counted() -> None:
    result = judge("Lunch Bag Red Retrospot\nJumbo Bag Pink Polkadot", ["20725"], "", BY_NAME, 0.85)
    assert result == {"ranked": ["21931"], "unmatched": 0, "duplicates": 0, "repeated": 1}


def test_a_shared_name_stands_for_the_hidden_product_when_it_is_one_of_them() -> None:
    assert ranked("Party Bunting", hidden="47566B") == ["47566B"]
    assert ranked("Party Bunting", hidden="20725") == ["47566"]


def test_a_shared_name_skips_the_product_already_in_the_basket() -> None:
    assert ranked("Party Bunting", visible=["47566"]) == ["47566B"]
    assert ranked("Party Bunting", visible=["47566", "47566B"]) == []


def test_prompt_lists_the_basket_and_optionally_the_candidates() -> None:
    prompt = build_prompt(["Party Bunting"], ["Lunch Bag Red Retrospot"])
    assert "- Party Bunting\n" in prompt
    assert "Choose from these products of the shop:\n- Lunch Bag Red Retrospot" in prompt
    assert prompt.endswith("Do not repeat a product already in the basket.")
    assert "Choose from" not in build_prompt(["Party Bunting"], None)


def test_llm_sample_is_seeded_numbered_and_in_case_order(later_baskets: list[Basket]) -> None:
    sample = llm_sample(later_baskets, 5)
    assert len(sample) == 5
    assert sample == llm_sample(later_baskets, 5)
    numbers = [n for n, _, _ in sample]
    assert numbers == sorted(numbers)


def test_llm_sample_larger_than_the_cases_takes_them_all(later_baskets: list[Basket]) -> None:
    every_case = [(n, *case) for n, case in enumerate(holdouts(later_baskets))]
    assert llm_sample(later_baskets, 10_000) == every_case


def test_a_limit_below_one_is_rejected() -> None:
    with pytest.raises(ValueError, match="limit must be at least 1"):
        LlmConfig(limit=0)


@pytest.fixture
def cfg(data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LlmConfig:
    """A run of five baskets against a model that always gives the same three lines."""

    def complete(_: str) -> dict[str, Any]:
        text = "Item 10001\nItem 10001\nA Boat"
        return {"text": text, "prompt_tokens": 10, "output_tokens": 5, "latency_ms": 1.0}

    monkeypatch.setattr(llm, "ollama_completion", lambda *_: complete)
    return LlmConfig(limit=5, data_dir=str(data_dir), runs_dir=str(tmp_path / "runs"))


def test_a_run_writes_one_row_per_basket_and_a_summary(cfg: LlmConfig) -> None:
    run_dir = run_llm(cfg)
    rows = read_jsonl(run_dir / "predictions.jsonl")
    assert len(rows) == 5
    assert all(row["ranked"] in ([], ["10001"]) for row in rows)
    summary = read_json(run_dir / "summary.json")
    assert (summary["n"], summary["unmatched_lines"], summary["duplicate_lines"]) == (5, 5, 5)


def test_resume_with_the_same_config_asks_nothing_twice(cfg: LlmConfig) -> None:
    run_dir = run_llm(cfg)
    before = (run_dir / "predictions.jsonl").read_text(encoding="utf-8")
    assert run_llm(cfg, run_dir) == run_dir
    assert (run_dir / "predictions.jsonl").read_text(encoding="utf-8") == before


def test_resume_refuses_a_config_that_differs_from_the_stored_one(cfg: LlmConfig) -> None:
    run_dir = run_llm(cfg)
    other = LlmConfig(limit=7, data_dir=cfg.data_dir, runs_dir=cfg.runs_dir)
    with pytest.raises(ValueError, match=r"other settings \(limit: 5, now 7\)"):
        run_llm(other, run_dir)
    assert read_json(run_dir / "summary.json")["n"] == 5


def test_without_test_baskets_no_run_directory_is_created(cfg: LlmConfig) -> None:
    baskets = data.load_baskets(Path(cfg.data_dir))
    path = Path(cfg.data_dir) / "baskets.parquet"
    baskets[baskets["date"] < SPLIT_DATE].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="nothing to ask the model"):
        run_llm(cfg)
    assert not Path(cfg.runs_dir).exists()


def test_rematch_rebuilds_the_rows_from_the_stored_answers(cfg: LlmConfig) -> None:
    run_dir = run_llm(cfg)
    rows = read_jsonl(run_dir / "predictions.jsonl")
    summary = read_json(run_dir / "summary.json")
    stale = [{**row, "ranked": [], "unmatched": 9} for row in rows]
    (run_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in stale), encoding="utf-8"
    )
    rematch(run_dir)
    assert read_jsonl(run_dir / "predictions.jsonl") == rows
    assert read_json(run_dir / "summary.json") == summary
