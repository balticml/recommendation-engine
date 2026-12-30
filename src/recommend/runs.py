"""Where every stage reads and writes: the data and run directories and their JSON files.

A run directory is `runs/<timestamp>-<name>/`. It always holds `config.yaml` (the settings it
ran with) and `summary.json` (`run_summary` plus stage-specific fields); `recommend-eval`
adds `eval.json`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import yaml

DATA_DIR = Path("data")
RUNS_DIR = Path("runs")


def new_run_dir(root: str | Path, name: str) -> Path:
    """Create `<root>/<timestamp>-<name>/`; an existing one is an error, never overwritten."""
    run = Path(root) / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
    run.mkdir(parents=True, exist_ok=False)
    return run


def write_config(run_dir: Path, config: dict[str, Any]) -> None:
    """Write the settings a run actually ran with to `config.yaml`."""
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def read_config(run_dir: Path) -> dict[str, Any]:
    """The settings a run ran with, from its `config.yaml`."""
    config: dict[str, Any] = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    return config


def run_summary(name: str, model: str, seconds: float, params: int | None) -> dict[str, Any]:
    """The fields of `summary.json` that every stage writes and the report reads."""
    return {"name": name, "model": model, "seconds": round(seconds, 1), "params": params}


def write_json(path: str | Path, obj: object) -> None:
    """Write indented UTF-8 JSON, creating the parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """One JSON object per non-empty line."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]
