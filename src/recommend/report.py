"""Build the README results table from finished runs. Nothing is typed by hand.

    recommend-report
    recommend-report --readme README.md

Reads `runs/*/eval.json` + `summary.json` and `artifacts/*/export.json`, prints Markdown and
optionally writes it between the `RESULTS` markers of a README.
"""

from __future__ import annotations

from pathlib import Path

from recommend.cli import parser, utf8_console
from recommend.protocol import SPLIT_DATE
from recommend.runs import RUNS_DIR, read_json

BEGIN, END = "<!-- RESULTS:BEGIN -->", "<!-- RESULTS:END -->"
NA = "—"


def markdown_table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def results_table(runs_dir: Path) -> str:
    """One row per evaluated run; coverage only when the run saw every test basket."""
    head = ["run", "method", "HR@10 %", "MRR@10", "coverage@10 %", "n baskets", "seconds", "notes"]
    rows = []
    for f in sorted(runs_dir.glob("*/eval.json")):
        e, s = read_json(f), read_json(f.with_name("summary.json"))
        notes = []
        if s["params"]:
            notes.append(f"{s['params']:,} params")
        if "latency_ms_median" in s:
            notes.append(
                f"{s['latency_ms_median']:.0f} ms per basket, {s['unmatched_lines']} unmatched"
            )
        rows.append(
            [
                e["run"],
                e["model"],
                f"{100 * e['hr10']:.1f}",
                f"{e['mrr10']:.3f}",
                f"{100 * e['coverage10']:.1f}" if e["n"] == e["n_test"] else NA,
                str(e["n"]),
                f"{s['seconds']:.0f}",
                "; ".join(notes) or NA,
            ]
        )
    return markdown_table(head, rows)


def export_table(artifacts_dir: Path) -> str:
    head = ["artifact", "items", "neighbours", "embedding", "map", "catalogue.json", "model.json"]
    rows = []
    for f in sorted(artifacts_dir.glob("*/export.json")):
        e = read_json(f)
        size = e["size_kb"]
        rows.append(
            [
                f.parent.name,
                f"{e['items']:,}",
                f"{e['neighbors']:,} ({size['neighbors']} KB)",
                f"int8 × {e['embedding_dim']} ({size['embedding']} KB)",
                f"{size['map']} KB",
                f"{size['catalogue.json']} KB",
                f"{size['model.json']} KB",
            ]
        )
    return markdown_table(head, rows)


def inject(readme: Path, block: str) -> None:
    text = readme.read_text(encoding="utf-8")
    start, end = text.index(BEGIN) + len(BEGIN), text.index(END)
    readme.write_text(text[:start] + "\n" + block.strip() + "\n" + text[end:], encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    utf8_console()
    p = parser(__doc__)
    p.add_argument("--runs", type=Path, default=RUNS_DIR)
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p.add_argument("--readme", type=Path, default=None)
    a = p.parse_args(argv)
    block = "\n\n".join(
        [
            f"**Leave-one-out on the test baskets (from {SPLIT_DATE:%d %B %Y})**",
            results_table(a.runs),
            "**Browser artifact**",
            export_table(a.artifacts),
        ]
    )
    print(block)
    if a.readme:
        inject(a.readme, block)


if __name__ == "__main__":
    main()
