from pathlib import Path

import pytest

from recommend.report import BEGIN, END, export_table, inject, results_table
from recommend.runs import write_json


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    """A co-occurrence run on every test basket and an LLM run on a sample of 300."""
    root = tmp_path / "runs"
    write_json(
        root / "a-cooccurrence" / "summary.json",
        {"name": "cooccurrence", "model": "cooccurrence", "seconds": 13.2, "params": 73926},
    )
    write_json(
        root / "a-cooccurrence" / "eval.json",
        {
            "run": "a-cooccurrence",
            "model": "cooccurrence",
            "hr10": 0.2195,
            "mrr10": 0.106,
            "coverage10": 0.509,
            "n": 4957,
            "n_test": 4957,
        },
    )
    write_json(
        root / "b-llm" / "summary.json",
        {
            "name": "llm",
            "model": "qwen",
            "seconds": 194.0,
            "params": None,
            "latency_ms_median": 1232.4,
            "unmatched_lines": 674,
        },
    )
    write_json(
        root / "b-llm" / "eval.json",
        {
            "run": "b-llm",
            "model": "qwen",
            "hr10": 0.0133,
            "mrr10": 0.01,
            "coverage10": 0.2654,
            "n": 300,
            "n_test": 4957,
        },
    )
    return root


def test_a_run_row_shows_percentages_and_its_parameter_count(runs: Path) -> None:
    row = "| a-cooccurrence | cooccurrence | 21.9 | 0.106 | 50.9 | 4957 | 13 | 73,926 params |"
    assert row in results_table(runs)


def test_a_sampled_run_shows_no_coverage_and_its_latency(runs: Path) -> None:
    row = "| b-llm | qwen | 1.3 | 0.010 | — | 300 | 194 | 1232 ms per basket, 674 unmatched |"
    assert row in results_table(runs)


def test_the_export_row_shows_counts_and_sizes(tmp_path: Path) -> None:
    write_json(
        tmp_path / "shop" / "export.json",
        {
            "items": 3791,
            "neighbors": 73926,
            "embedding_dim": 64,
            "size_kb": {
                "catalogue.json": 243,
                "model.json": 1686,
                "neighbors": 856,
                "embedding": 798,
                "map": 41,
            },
        },
    )
    row = "| shop | 3,791 | 73,926 (856 KB) | int8 × 64 (798 KB) | 41 KB | 243 KB | 1686 KB |"
    assert row in export_table(tmp_path)


def test_inject_replaces_only_what_is_between_the_markers(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(f"# x\n\n{BEGIN}\nold\n{END}\n\nrest\n", encoding="utf-8")
    inject(readme, "new block")
    assert readme.read_text(encoding="utf-8") == f"# x\n\n{BEGIN}\nnew block\n{END}\n\nrest\n"


def test_inject_without_markers_fails_loudly(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# no markers\n", encoding="utf-8")
    with pytest.raises(ValueError, match="substring not found"):
        inject(readme, "block")
