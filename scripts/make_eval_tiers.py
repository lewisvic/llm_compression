"""Build deterministic stratified tier evaluation splits, disjoint from the quick-100 sets.

Creates:
  data/mmlu_pro_2000.jsonl   (2,000 MMLU-Pro test items, stratified by category, excluding quick-100)
  data/livebench_200.jsonl   (200 LiveBench items, proportional across all 6 categories, excluding quick-100)
  data/TIERS.json            (manifest with counts, seeds, category breakdown)
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_jsonl(p: Path):
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(rows, p: Path):
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def largest_remainder_quota(pool_counts: Counter, total: int) -> dict[str, int]:
    s = sum(pool_counts.values())
    exact = {k: v * total / s for k, v in pool_counts.items()}
    quotas = {k: int(exact[k]) for k in sorted(exact)}
    rem = total - sum(quotas.values())
    order = sorted(exact, key=lambda k: (-(exact[k] - quotas[k]), k))
    for k in order[:rem]:
        quotas[k] += 1
    return quotas


def stratified_sample(rows, n: int, seed: int, exclude_ids: set, id_key: str = "question_id"):
    rng = random.Random(seed)
    pool = [r for r in rows if r.get(id_key) not in exclude_ids]
    by_cat = defaultdict(list)
    for r in pool:
        by_cat[r["category"]].append(r)
    for k in by_cat:
        rng.shuffle(by_cat[k])
    quotas = largest_remainder_quota(Counter({k: len(v) for k, v in by_cat.items()}), n)
    chosen = []
    for cat in sorted(by_cat):
        chosen.extend(by_cat[cat][: quotas[cat]])
    rng.shuffle(chosen)
    return chosen, {cat: quotas[cat] for cat in sorted(quotas)}


def main():
    mmlu_all = load_jsonl(DATA / "mmlu_pro_test.jsonl")
    mmlu_100 = load_jsonl(DATA / "mmlu_pro_100.jsonl")
    ex_mmlu = {r["question_id"] for r in mmlu_100}
    # Also exclude by question text in case IDs differ in format.
    ex_mmlu_q = {r["question"] for r in mmlu_100}
    mmlu_pool = [r for r in mmlu_all if r["question"] not in ex_mmlu_q]
    mmlu_sel, mmlu_cats = stratified_sample(mmlu_pool, 2000, seed=1234, exclude_ids=ex_mmlu)
    save_jsonl(mmlu_sel, DATA / "mmlu_pro_2000.jsonl")

    lb_all = load_jsonl(DATA / "livebench_test_all.jsonl")
    lb_100 = load_jsonl(DATA / "livebench_100.jsonl")
    ex_lb = {r["question_id"] for r in lb_100}
    lb_sel, lb_cats = stratified_sample(lb_all, 200, seed=1234, exclude_ids=ex_lb)
    save_jsonl(lb_sel, DATA / "livebench_200.jsonl")

    manifest = {
        "seed": 1234,
        "excluded_quick_100": True,
        "mmlu_pro_2000": {
            "file": "data/mmlu_pro_2000.jsonl", "count": len(mmlu_sel),
            "category_counts": mmlu_cats, "pool_size": len(mmlu_pool),
        },
        "livebench_200": {
            "file": "data/livebench_200.jsonl", "count": len(lb_sel),
            "category_counts": lb_cats, "pool_size": len(lb_all) - len(ex_lb),
        },
    }
    (DATA / "TIERS.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
