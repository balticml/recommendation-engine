"""The LLM baseline: an open model asked in plain words which products a basket is missing.

    recommend-baseline --config configs/baseline-qwen2.5-7b.yaml             # free answers
    recommend-baseline --config configs/baseline-qwen2.5-7b-candidates.yaml  # picks from 100 names

    recommend-baseline --rematch runs/<dir>                                  # no model call

The model runs on a local Ollama server. It sees the product names of a seeded sample of test
baskets and answers with product names, one per line; a line is matched to the catalogue by
normalised exact name, then by difflib at `match_cutoff`. Lines that name no product, lines
that name a product a second time and products already in the basket are counted and dropped.
Predictions are appended to `predictions.jsonl` with the raw answer, so an interrupted run
resumes with `--resume <run dir>`, and `--rematch <run dir>` applies the matching rules to the
stored answers again.
"""

from __future__ import annotations

import difflib
import json
import random
import re
import time
from collections.abc import Callable, Collection
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from recommend import data
from recommend.config import from_mapping
from recommend.evaluate import MIN_HOLDOUT_ITEMS, holdouts
from recommend.models import Basket, Popularity
from recommend.protocol import HOLDOUT_SEED, TOP_K
from recommend.runs import (
    DATA_DIR,
    RUNS_DIR,
    new_run_dir,
    read_config,
    read_json,
    read_jsonl,
    run_summary,
    write_config,
    write_json,
)

LlmCase = tuple[int, Basket, str]  # (case number, visible items, hidden item)
ByName = dict[str, list[str]]  # normalised product name -> the ids printed under it


@dataclass
class LlmConfig:
    name: str = "qwen2.5-7b"
    model: str = "qwen2.5:7b-instruct-q4_K_M"
    host: str = "http://localhost:11434"
    limit: int = 300  # test baskets in the seeded sample the LLM sees
    # 0: free answers; n: choose from the n most popular train items not in the basket
    candidates: int = 0
    parallel: int = 2
    num_predict: int = 300
    num_ctx: int = 4096
    timeout_s: float = 120.0
    match_cutoff: float = 0.85
    data_dir: str = str(DATA_DIR)
    runs_dir: str = str(RUNS_DIR)

    def __post_init__(self) -> None:
        if self.limit < 1:
            raise ValueError(f"limit must be at least 1 test basket, got {self.limit}")


@dataclass(frozen=True)
class Matched:
    """The answer lines of one basket, matched to the catalogue."""

    names: list[str]  # normalised catalogue names in answer order, each once
    unmatched: int  # lines that name no product of the shop
    duplicates: int  # lines that name a product an earlier line named


_NOT_WORD = re.compile(r"[^a-z0-9 ]+")
_LIST_MARK = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")


def normalise(name: str) -> str:
    """Lower case, punctuation as spaces, single spaces: the key names are matched on."""
    return " ".join(_NOT_WORD.sub(" ", name.lower()).split())


def build_prompt(names: list[str], candidates: list[str] | None) -> str:
    """The question for one basket, optionally with the products to choose from."""
    lines = ["A customer of an online gift shop has these products in the basket:"]
    lines += [f"- {n}" for n in names]
    if candidates:
        lines += ["", "Choose from these products of the shop:"]
        lines += [f"- {n}" for n in candidates]
    lines += [
        "",
        (
            f"List the {TOP_K} products this customer is most likely to add next, most likely"
            " first, one product name per line, nothing else. Do not repeat a product already in"
            " the basket."
        ),
    ]
    return "\n".join(lines)


def names_index(catalogue: list[dict[str, Any]]) -> ByName:
    """{normalised name: ids in catalogue order}; a few names are shared by two products."""
    by_name: ByName = {}
    for product in catalogue:
        by_name.setdefault(normalise(product["name"]), []).append(product["id"])
    return by_name


def match_answers(text: str, known: Collection[str], cutoff: float) -> Matched:
    """Match every non-empty answer line to one of the `known` normalised names."""
    names = list(known)
    matched: list[str] = []
    unmatched = duplicates = 0
    for raw in text.splitlines():
        if not raw.strip():
            continue
        line = normalise(_LIST_MARK.sub("", raw))
        name = (
            line
            if line in known
            else next(iter(difflib.get_close_matches(line, names, 1, cutoff)), None)
        )
        if name is None:
            unmatched += 1
        elif name in matched:
            duplicates += 1
        else:
            matched.append(name)
    return Matched(matched, unmatched, duplicates)


def judge(
    answer: str, visible: Basket, hidden: str, by_name: ByName, cutoff: float
) -> dict[str, Any]:
    """The ranking an answer stands for and the lines dropped on the way.

    A product already in the basket is dropped, the exclusion every method gets. A name that
    several products share stands for the hidden product when it is one of them, otherwise for
    the first of them not in the basket: the model answers in names, so it gets the benefit
    of the doubt.
    """
    matched = match_answers(answer, by_name, cutoff)
    in_basket = set(visible)
    ranked = []
    for name in matched.names:
        free = [i for i in by_name[name] if i not in in_basket]
        if free:
            ranked.append(hidden if hidden in free else free[0])
    return {
        "ranked": ranked[:TOP_K],
        "unmatched": matched.unmatched,
        "duplicates": matched.duplicates,
        "repeated": len(matched.names) - len(ranked),
    }


def prediction(
    case: LlmCase, out: dict[str, Any], by_name: ByName, cutoff: float
) -> dict[str, Any]:
    """A row of `predictions.jsonl`: the case, the model's output and how it was matched."""
    n, visible, hidden = case
    return {
        "case": n,
        "visible": visible,
        "hidden": hidden,
        "answer": out["text"],
        **judge(out["text"], visible, hidden, by_name, cutoff),
        "prompt_tokens": out["prompt_tokens"],
        "output_tokens": out["output_tokens"],
        "latency_ms": out["latency_ms"],
    }


def ollama_completion(cfg: LlmConfig, client: httpx.Client) -> Callable[[str], dict[str, Any]]:
    """Return prompt -> {text, prompt_tokens, output_tokens, latency_ms}, greedy and seeded."""
    options = {
        "temperature": 0.0,
        "seed": HOLDOUT_SEED,
        "num_predict": cfg.num_predict,
        "num_ctx": cfg.num_ctx,
    }

    def complete(prompt: str) -> dict[str, Any]:
        body = {
            "model": cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": options,
        }
        t0 = time.perf_counter()
        r = client.post("/api/chat", json=body)
        r.raise_for_status()
        j = r.json()
        return {
            "text": j["message"]["content"],
            "prompt_tokens": j.get("prompt_eval_count"),
            "output_tokens": j.get("eval_count"),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    return complete


def llm_sample(test: list[Basket], limit: int) -> list[LlmCase]:
    """Draw a seeded sample of the leave-one-out cases, numbered, in case order."""
    cases = holdouts(test)
    picked = sorted(random.Random(HOLDOUT_SEED).sample(range(len(cases)), min(limit, len(cases))))
    return [(n, *cases[n]) for n in picked]


def llm_summary(cfg: LlmConfig, rows: list[dict[str, Any]], seconds: float) -> dict[str, Any]:
    """`summary.json` of an LLM run: answer quality, tokens and latency over its rows."""
    n = len(rows)
    return {
        **run_summary(cfg.name, cfg.model, seconds, None),
        "n": n,
        "candidates": cfg.candidates,
        "unmatched_lines": sum(r["unmatched"] for r in rows),
        "duplicate_lines": sum(r["duplicates"] for r in rows),
        "repeated_lines": sum(r["repeated"] for r in rows),
        "prompt_tokens_mean": round(sum(r["prompt_tokens"] or 0 for r in rows) / n, 1),
        "output_tokens_mean": round(sum(r["output_tokens"] or 0 for r in rows) / n, 1),
        "latency_ms_median": sorted(r["latency_ms"] for r in rows)[n // 2],
    }


def check_same_config(run_dir: Path, cfg: LlmConfig) -> None:
    """Refuse to continue a run with settings other than the ones it was started with."""
    stored, given = read_config(run_dir), asdict(cfg)
    changed = sorted(k for k in stored.keys() | given.keys() if stored.get(k) != given.get(k))
    if changed:
        detail = ", ".join(f"{k}: {stored.get(k)!r}, now {given.get(k)!r}" for k in changed)
        raise ValueError(
            f"{run_dir} was started with other settings ({detail}); "
            "resume it with its own config.yaml or start a new run"
        )


def run_llm(cfg: LlmConfig, run_dir: Path | None = None) -> Path:
    """Ask the LLM about every sampled case not yet in `run_dir`; return the run directory."""
    data_dir = Path(cfg.data_dir)
    train, test = data.split(data.load_baskets(data_dir))
    cases = llm_sample(test, cfg.limit)
    if not cases:
        raise ValueError(
            f"no test basket with {MIN_HOLDOUT_ITEMS} or more products in {data_dir}: "
            "nothing to ask the model"
        )
    if run_dir is None:
        run_dir = new_run_dir(cfg.runs_dir, cfg.name)
        write_config(run_dir, asdict(cfg))
    else:
        check_same_config(run_dir, cfg)
    catalogue = data.load_catalogue(data_dir)
    name_of = {c["id"]: c["name"] for c in catalogue}
    by_name = names_index(catalogue)
    popular = [i for i, _ in Popularity().fit(train).recommend([], len(catalogue))]
    pred_path = run_dir / "predictions.jsonl"
    done = {row["case"]: row for row in read_jsonl(pred_path)} if pred_path.exists() else {}
    client = httpx.Client(base_url=cfg.host, timeout=cfg.timeout_s)
    complete = ollama_completion(cfg, client)

    def query(case: LlmCase) -> dict[str, Any]:
        _, visible, _ = case
        in_basket = set(visible)
        candidates = [name_of[i] for i in popular if i not in in_basket][: cfg.candidates] or None
        out = complete(build_prompt([name_of[i] for i in visible], candidates))
        return prediction(case, out, by_name, cfg.match_cutoff)

    todo = [case for case in cases if case[0] not in done]
    t0 = time.time()
    with (
        client,
        pred_path.open("a", encoding="utf-8") as fh,
        ThreadPoolExecutor(cfg.parallel) as pool,
    ):
        for row in pool.map(query, todo):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            done[row["case"]] = row
            if len(done) % 50 == 0:
                print(f"  {len(done)}/{len(cases)} ({time.time() - t0:.0f}s)")
    rows = [done[n] for n, _, _ in cases]
    write_json(run_dir / "summary.json", llm_summary(cfg, rows, time.time() - t0))
    print(f"done: {cfg.model} -> {run_dir}")
    return run_dir


def rematch(run_dir: Path) -> Path:
    """Match the stored answers of a finished LLM run again; the model is not called.

    Rewrites `predictions.jsonl` and `summary.json` (the run's seconds are kept); run
    `recommend-eval` on the directory afterwards.
    """
    cfg = from_mapping(LlmConfig, read_config(run_dir))
    by_name = names_index(data.load_catalogue(Path(cfg.data_dir)))
    pred_path = run_dir / "predictions.jsonl"
    rows = [
        prediction(
            (row["case"], row["visible"], row["hidden"]),
            {**row, "text": row["answer"]},
            by_name,
            cfg.match_cutoff,
        )
        for row in read_jsonl(pred_path)
    ]
    lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in rows]
    pred_path.write_text("".join(lines), encoding="utf-8", newline="\n")
    seconds = read_json(run_dir / "summary.json")["seconds"]
    write_json(run_dir / "summary.json", llm_summary(cfg, rows, seconds))
    print(f"rematched: {len(rows)} answers -> {run_dir}")
    return run_dir
