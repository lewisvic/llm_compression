#!/usr/bin/env python
"""Offline re-scoring helper for saved LiveBench evaluation JSONs (CPU only).

Re-scores LiveBench records using the current deterministic scorers in
`eval_benchmarks.py` without touching raw responses or re-running inference.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import eval_benchmarks as ev  # noqa: E402


def rescore_file(
    result_path: Path,
    categories: set[str] | None = None,
    in_place: bool = False,
) -> dict[str, Any]:
    data = json.loads(result_path.read_text(encoding="utf-8"))
    lb = data["results"]["livebench"]
    data_file = Path(lb["data_file"])
    rows_by_id = {r["question_id"]: r for r in ev.load_jsonl(data_file)}

    before_overall = float(lb["accuracy"])
    before_cat = {k: dict(v) for k, v in lb.get("by_category", {}).items()}
    before_task = {k: dict(v) for k, v in lb.get("by_task", {}).items()}

    changed = []
    for rec in lb["records"]:
        cat = str(rec.get("category", ""))
        if categories is not None and cat not in categories:
            continue
        qid = rec["question_id"]
        row = rows_by_id[qid]
        # Prefer untruncated post_think_response when thinking closed cleanly.
        if rec.get("think_closed") and "post_think_response" in rec:
            text = rec["post_think_response"]
        else:
            text = rec["response"]
        old_score = float(rec["score"])
        new_score, new_parsed = ev.score_livebench_example(row, text)
        rec["score"] = float(new_score)
        rec["correct"] = bool(new_score >= 1.0 - 1e-9)
        rec["parsed"] = new_parsed
        if abs(new_score - old_score) > 1e-9:
            changed.append(
                {
                    "question_id": qid,
                    "category": cat,
                    "task": rec.get("task"),
                    "old_score": old_score,
                    "new_score": float(new_score),
                }
            )

    records = lb["records"]
    new_overall = sum(float(r["score"]) for r in records) / len(records) if records else 0.0
    by_cat: dict[str, list[float]] = defaultdict(list)
    by_task: dict[str, list[float]] = defaultdict(list)
    for r in records:
        if r.get("category") is not None:
            by_cat[str(r["category"])].append(float(r["score"]))
        if r.get("task"):
            by_task[f"{r['category']}/{r['task']}"].append(float(r["score"]))

    lb["accuracy"] = new_overall
    lb["by_category"] = {k: {"count": len(v), "accuracy": sum(v) / len(v)} for k, v in sorted(by_cat.items())}
    lb["by_task"] = {k: {"count": len(v), "accuracy": sum(v) / len(v)} for k, v in sorted(by_task.items())}
    if "overall" in data and "livebench" in data["overall"]:
        data["overall"]["livebench"]["accuracy"] = new_overall

    if in_place:
        tmp_path = result_path.with_suffix(result_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_path.replace(result_path)

    return {
        "changed": changed,
        "before_overall": before_overall,
        "after_overall": new_overall,
        "before_cat": before_cat,
        "after_cat": lb["by_category"],
        "before_task": before_task,
        "after_task": lb["by_task"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_json", help="Path to evaluation results JSON.")
    parser.add_argument(
        "--categories",
        default="coding,data_analysis",
        help="Comma-separated LiveBench categories to re-score, or 'all'.",
    )
    parser.add_argument("--in-place", action="store_true", help="Update the JSON file in-place.")
    args = parser.parse_args()

    cats = None if args.categories.strip().lower() == "all" else {c.strip() for c in args.categories.split(",") if c.strip()}
    summary = rescore_file(Path(args.result_json), categories=cats, in_place=args.in_place)
    print(f"Changed records: {len(summary['changed'])}")
    for c in summary["changed"]:
        print(f"  {c['category']}/{c['task']} {c['question_id'][:12]}: {c['old_score']:.4f} -> {c['new_score']:.4f}")
    print(f"\nOverall livebench: {summary['before_overall']:.6f} -> {summary['after_overall']:.6f}")
    for cat in sorted(summary["after_cat"]):
        b = summary["before_cat"][cat]["accuracy"]
        a = summary["after_cat"][cat]["accuracy"]
        n = summary["after_cat"][cat]["count"]
        marker = " *" if abs(a - b) > 1e-9 else ""
        print(f"  category {cat:22s} (n={n:2d}): {b:.6f} -> {a:.6f}{marker}")
    for task in sorted(summary["after_task"]):
        b = summary["before_task"][task]["accuracy"]
        a = summary["after_task"][task]["accuracy"]
        n = summary["after_task"][task]["count"]
        marker = " *" if abs(a - b) > 1e-9 else ""
        print(f"  task     {task:35s} (n={n:2d}): {b:.6f} -> {a:.6f}{marker}")


if __name__ == "__main__":
    main()
