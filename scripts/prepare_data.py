#!/usr/bin/env python
"""Download and prepare compact local MMLU-Pro and LiveBench datasets.

Outputs (all under ./data relative to the project root):
  mmlu_pro_test.jsonl          full MMLU-Pro test split (compact fields)
  mmlu_pro_100.jsonl           deterministic stratified 100-example quick split
  livebench_<category>.jsonl   compact full LiveBench test split per category
  livebench_test_all.jsonl     all six categories combined (compact)
  livebench_100.jsonl          deterministic stratified 100-example quick split
  DATA_SUMMARY.json / DATA_SUMMARY.md

Heavy unused fields (notably coding private_test_cases and original_json) are dropped.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_HF_HOME = PROJECT_ROOT / "models" / ".hf_home"

LIVEBENCH_CATEGORIES = [
    "language",
    "reasoning",
    "math",
    "data_analysis",
    "instruction_following",
    "coding",
]
LIVEBENCH_QUOTAS = {
    "math": 20,
    "reasoning": 20,
    "instruction_following": 20,
    "language": 15,
    "data_analysis": 15,
    "coding": 10,
}
MMLU_QUICK_N = 100
LIVEBENCH_QUICK_N = 100
SEED = 42


def _jsonable(obj: Any) -> Any:
    """Convert datasets values (datetimes, numpy scalars, etc.) to JSON-safe objects."""
    if isinstance(obj, (_dt.datetime, _dt.date)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    # numpy scalars / arrays
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            return obj.item()
        except Exception:
            pass
    if hasattr(obj, "tolist"):
        try:
            return obj.tolist()
        except Exception:
            pass
    return obj


def _clean_row(row: dict[str, Any]) -> dict[str, Any]:
    return {k: _jsonable(v) for k, v in row.items()}


def build_prompt_from_turns(turns: Any) -> str:
    """Construct a single prompt string from LiveBench `turns`."""
    if isinstance(turns, str):
        return turns
    if not turns:
        return ""
    turns = [str(t) for t in turns]
    if len(turns) == 1:
        return turns[0]
    # Most LiveBench rows have a single user turn. If multiple, alternate roles.
    parts = []
    for i, t in enumerate(turns):
        if i == 0:
            parts.append(t)
        else:
            role = "Assistant" if i % 2 == 1 else "User"
            parts.append(f"\n{role}:\n{t}")
    return "".join(parts)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# MMLU-Pro
# ---------------------------------------------------------------------------


def prepare_mmlu_pro(data_dir: Path, seed: int = SEED) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    rows: list[dict[str, Any]] = []
    for r in ds:
        options = list(r["options"])
        answer_index = r.get("answer_index")
        answer = r.get("answer")
        if answer is None and answer_index is not None:
            answer = "ABCDEFGHIJ"[int(answer_index)]
        if answer_index is None and isinstance(answer, str) and answer:
            answer_index = "ABCDEFGHIJ".index(answer[0].upper())
        rows.append(
            _clean_row(
                {
                    "question_id": r["question_id"],
                    "question": r["question"],
                    "options": options,
                    "answer": answer,
                    "answer_index": int(answer_index),
                    "category": r["category"],
                }
            )
        )
    rows.sort(key=lambda x: (str(x["category"]), str(x["question_id"])))
    _write_jsonl(data_dir / "mmlu_pro_test.jsonl", rows)

    # Deterministic stratified sample across all categories.
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    cats = sorted(by_cat)
    n = MMLU_QUICK_N
    # Largest-remainder allocation ensuring >=1 per category.
    base = {c: max(1, n // len(cats)) for c in cats}
    remaining = n - sum(base.values())
    remainders = []
    for c in cats:
        exact = n * len(by_cat[c]) / len(rows)
        remainders.append((exact - int(exact), len(by_cat[c]), c))
    # Allocate remaining by fractional part first, then capacity.
    remainders.sort(reverse=True)
    idx = 0
    while remaining > 0:
        _, _, c = remainders[idx % len(remainders)]
        if base[c] < len(by_cat[c]):
            base[c] += 1
            remaining -= 1
        idx += 1
        if idx > len(remainders) * max(1, len(rows)):
            break
    # Make sure we do not exceed available rows.
    for c in cats:
        base[c] = min(base[c], len(by_cat[c]))
    if sum(base.values()) != n:
        # Top up/down deterministically (practically never needed).
        for c in cats:
            while sum(base.values()) < n and base[c] < len(by_cat[c]):
                base[c] += 1
        for c in reversed(cats):
            while sum(base.values()) > n and base[c] > 1:
                base[c] -= 1

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for c in cats:
        pool = sorted(by_cat[c], key=lambda x: str(x["question_id"]))
        chosen = rng.sample(pool, base[c])
        selected.extend(chosen)
    selected.sort(key=lambda x: (str(x["category"]), str(x["question_id"])))
    assert len(selected) == n, f"MMLU-Pro quick split has {len(selected)} rows"
    _write_jsonl(data_dir / "mmlu_pro_100.jsonl", selected)

    return {
        "full_count": len(rows),
        "full_categories": dict(sorted(Counter(r["category"] for r in rows).items())),
        "quick_count": len(selected),
        "quick_categories": dict(sorted(Counter(r["category"] for r in selected).items())),
        "quick_categories_represented": len(set(r["category"] for r in selected)),
    }


# ---------------------------------------------------------------------------
# LiveBench
# ---------------------------------------------------------------------------

LIVEBENCH_KEEP_FIELDS = [
    "question_id",
    "category",
    "task",
    "subtask",
    "turns",
    "ground_truth",
    "level",
    "hardness",
    "year",
    "expressions",
    "instruction_id_list",
    "kwargs",
    "task_prompt",
    "question_title",
    "public_test_cases",
    "partial_solution",
    "livebench_release_date",
    "livebench_removal_date",
    "release_date",
    "citation",
    "group",
    "movie_name",
]


def _compact_livebench_row(r: dict[str, Any], category: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in LIVEBENCH_KEEP_FIELDS:
        if k in r:
            v = r[k]
            if k == "partial_solution" and not v:
                continue
            out[k] = _jsonable(v)
    out["category"] = out.get("category") or category
    out["question_id"] = str(out.get("question_id", ""))
    out["task"] = out.get("task") or ""
    out["prompt"] = build_prompt_from_turns(out.get("turns"))
    # Coding private tests / original_json intentionally dropped (heavy).
    return out


def prepare_livebench(data_dir: Path, seed: int = SEED) -> dict[str, Any]:
    from datasets import load_dataset

    all_rows: list[dict[str, Any]] = []
    full_cats: dict[str, int] = {}
    task_counts: dict[str, dict[str, int]] = {}

    for cat in LIVEBENCH_CATEGORIES:
        ds = load_dataset(f"livebench/{cat}", split="test")
        rows = [_compact_livebench_row(dict(r), cat) for r in ds]
        rows.sort(key=lambda x: (str(x["task"]), str(x["question_id"])))
        _write_jsonl(data_dir / f"livebench_{cat}.jsonl", rows)
        full_cats[cat] = len(rows)
        tc = Counter(str(r["task"]) for r in rows)
        task_counts[cat] = dict(sorted(tc.items()))
        all_rows.extend(rows)

    all_rows.sort(key=lambda x: (str(x["category"]), str(x["task"]), str(x["question_id"])))
    _write_jsonl(data_dir / "livebench_test_all.jsonl", all_rows)

    # Stratified 100-example sample: fixed quota per category, spread across tasks.
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for cat in LIVEBENCH_CATEGORIES:
        quota = min(LIVEBENCH_QUOTAS[cat], full_cats[cat])
        cat_rows = [r for r in all_rows if r["category"] == cat]
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in cat_rows:
            by_task[str(r["task"])].append(r)
        tasks = sorted(by_task)
        # Even allocation across tasks, largest-remainder style.
        base = {t: quota // len(tasks) for t in tasks}
        rem = quota - sum(base.values())
        # give extras based on task pool size (fractional part)
        order = sorted(tasks, key=lambda t: (-len(by_task[t]), t))
        for i in range(rem):
            base[order[i % len(order)]] += 1
        for t in tasks:
            base[t] = min(base[t], len(by_task[t]))
        # Top up if a task was too small.
        deficit = quota - sum(base.values())
        if deficit > 0:
            for t in tasks:
                while deficit > 0 and base[t] < len(by_task[t]):
                    base[t] += 1
                    deficit -= 1
        for t in tasks:
            pool = sorted(by_task[t], key=lambda x: str(x["question_id"]))
            selected.extend(rng.sample(pool, base[t]))

    selected.sort(key=lambda x: (str(x["category"]), str(x["task"]), str(x["question_id"])))
    assert len(selected) == LIVEBENCH_QUICK_N, f"LiveBench quick split has {len(selected)} rows"
    _write_jsonl(data_dir / "livebench_100.jsonl", selected)

    return {
        "full_count": len(all_rows),
        "full_categories": full_cats,
        "full_tasks": task_counts,
        "quick_count": len(selected),
        "quick_categories": dict(sorted(Counter(r["category"] for r in selected).items())),
        "quick_tasks": {
            cat: dict(sorted(Counter(r["task"] for r in selected if r["category"] == cat).items()))
            for cat in LIVEBENCH_CATEGORIES
        },
        "quick_categories_represented": len(set(r["category"] for r in selected)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--only",
        choices=["all", "mmlu_pro", "livebench"],
        default="all",
        help="Which benchmark to prepare.",
    )
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "seed": args.seed,
        "data_dir": str(data_dir),
        "livebench_quick_quotas": LIVEBENCH_QUOTAS,
    }
    if args.only in ("all", "mmlu_pro"):
        print("[prepare_data] Loading MMLU-Pro ...", flush=True)
        summary["mmlu_pro"] = prepare_mmlu_pro(data_dir, seed=args.seed)
        print("[prepare_data] MMLU-Pro done:", summary["mmlu_pro"], flush=True)
    if args.only in ("all", "livebench"):
        print("[prepare_data] Loading LiveBench (6 categories) ...", flush=True)
        summary["livebench"] = prepare_livebench(data_dir, seed=args.seed)
        print("[prepare_data] LiveBench done:", json.dumps(summary["livebench"], indent=2), flush=True)

    # Merge with existing summary if only one benchmark was prepared.
    summary_path = data_dir / "DATA_SUMMARY.json"
    if args.only != "all" and summary_path.exists():
        try:
            old = json.loads(summary_path.read_text())
            for k in ("mmlu_pro", "livebench"):
                if k not in summary and k in old:
                    summary[k] = old[k]
        except Exception:
            pass
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    # Human-readable markdown summary.
    lines = ["# Dataset Summary", ""]
    lines.append(f"Generated: {summary['generated_at']}")
    lines.append(f"Seed: {args.seed}")
    lines.append("")
    if "mmlu_pro" in summary:
        m = summary["mmlu_pro"]
        lines.append("## MMLU-Pro")
        lines.append(f"- Full test split: **{m['full_count']}** examples (`data/mmlu_pro_test.jsonl`)")
        lines.append(f"- Quick split: **{m['quick_count']}** examples (`data/mmlu_pro_100.jsonl`)")
        lines.append(f"- Categories represented in quick split: {m['quick_categories_represented']}/{len(m['full_categories'])}")
        lines.append("")
        lines.append("| Category | Full | Quick |")
        lines.append("|---|---:|---:|")
        for cat, cnt in m["full_categories"].items():
            lines.append(f"| {cat} | {cnt} | {m['quick_categories'].get(cat, 0)} |")
        lines.append("")
    if "livebench" in summary:
        l = summary["livebench"]
        lines.append("## LiveBench")
        lines.append(f"- Full test split: **{l['full_count']}** examples (`data/livebench_test_all.jsonl` + per-category files)")
        lines.append(f"- Quick split: **{l['quick_count']}** examples (`data/livebench_100.jsonl`)")
        lines.append(f"- Categories represented in quick split: {l['quick_categories_represented']}/{len(LIVEBENCH_CATEGORIES)}")
        lines.append("")
        lines.append("| Category | Full | Quick | Tasks (Full) | Tasks (Quick) |")
        lines.append("|---|---:|---:|---|---|")
        for cat in LIVEBENCH_CATEGORIES:
            full_tasks = ", ".join(f"{k}:{v}" for k, v in l["full_tasks"][cat].items())
            quick_tasks = ", ".join(f"{k}:{v}" for k, v in l["quick_tasks"][cat].items())
            lines.append(
                f"| {cat} | {l['full_categories'][cat]} | {l['quick_categories'].get(cat, 0)} | {full_tasks} | {quick_tasks} |"
            )
        lines.append("")
    (data_dir / "DATA_SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"[prepare_data] Wrote {summary_path} and {data_dir / 'DATA_SUMMARY.md'}")


if __name__ == "__main__":
    main()
