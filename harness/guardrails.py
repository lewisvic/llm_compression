"""Tiered fidelity guardrail policies.

Tiers (user-directed iteration workflow):
- ``tier1`` (default during iteration): intended for large MMLU-Pro (e.g. 2,000 Q) +
  small LiveBench (e.g. 200 Q):
    * MMLU-Pro: max 5% relative drop.
    * LiveBench (overall + every category): generous margin — pass if within
      25% relative drop OR 0.10 absolute drop, whichever is more lenient.
- ``mmlu_only``: only MMLU-Pro checked (5% relative drop); LiveBench ignored even if present.
- ``strict`` (final evaluation): max 5% relative drop on every evaluated metric
  (MMLU-Pro, LiveBench overall, every LiveBench category).

If only a subset of benchmarks was evaluated (e.g. only ``mmlu_pro``), only the
evaluated benchmarks are checked; unevaluated baseline metrics are listed in
``not_evaluated`` and never cause a failure.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from . import stages as st

TIER_POLICIES: Dict[str, Dict[str, Any]] = {
    "tier1": {
        "max_relative_drop": 0.05,
        "max_relative_drop_by_prefix": {"mmlu_pro": 0.05, "livebench": 0.25},
        "max_absolute_drop_by_prefix": {"livebench": 0.10},
        "mmlu_only": False,
    },
    "mmlu_only": {
        "max_relative_drop": 0.05,
        "max_relative_drop_by_prefix": {"mmlu_pro": 0.05},
        "max_absolute_drop_by_prefix": None,
        "mmlu_only": True,
    },
    "strict": {
        "max_relative_drop": 0.05,
        "max_relative_drop_by_prefix": None,
        "max_absolute_drop_by_prefix": None,
        "mmlu_only": False,
    },
}


def extract_scores(obj: Dict[str, Any]) -> Dict[str, float]:
    """Extract flat scores {mmlu_pro, livebench, livebench/<cat>} from an eval result dict."""
    if isinstance(obj.get("scores_flat"), dict) and obj["scores_flat"]:
        return {k: float(v) for k, v in obj["scores_flat"].items()}
    out: Dict[str, float] = {}
    results = obj.get("results", obj)
    if isinstance(results, dict):
        if isinstance(results.get("mmlu_pro"), dict) and "accuracy" in results["mmlu_pro"]:
            out["mmlu_pro"] = float(results["mmlu_pro"]["accuracy"])
        lb = results.get("livebench")
        if isinstance(lb, dict):
            if "accuracy" in lb:
                out["livebench"] = float(lb["accuracy"])
            for cat, v in (lb.get("by_category") or {}).items():
                if isinstance(v, dict) and "accuracy" in v:
                    out[f"livebench/{cat}"] = float(v["accuracy"])
    return out


def compute_guardrail(
    baseline_raw: Dict[str, Any],
    scores: Dict[str, float],
    tier: str = "tier1",
    max_relative_drop: Optional[float] = None,
) -> Dict[str, Any]:
    if tier not in TIER_POLICIES:
        raise ValueError(f"unknown guardrail tier '{tier}'; options: {sorted(TIER_POLICIES)}")
    spec = TIER_POLICIES[tier]
    base_scores = extract_scores(baseline_raw)
    # Filter baseline to metrics present in `scores` (never evaluate a metric that
    # wasn't run; always check every metric that WAS run unless mmlu_only tier).
    base_filtered = {}
    for k, v in base_scores.items():
        if spec["mmlu_only"] and not (k == "mmlu_pro" or k.startswith("mmlu_pro/")):
            continue
        if k in scores:
            base_filtered[k] = v
    new_filtered = {k: v for k, v in scores.items() if k in base_filtered}
    mrd = max_relative_drop if max_relative_drop is not None else spec["max_relative_drop"]
    rel_prefix = spec["max_relative_drop_by_prefix"]
    abs_prefix = spec["max_absolute_drop_by_prefix"]
    if max_relative_drop is not None and spec["mmlu_only"]:
        rel_prefix = {"mmlu_pro": max_relative_drop}
    guard = st.check_fidelity_guardrail(
        base_filtered,
        new_filtered,
        max_relative_drop=mrd,
        max_relative_drop_by_prefix=rel_prefix,
        max_absolute_drop_by_prefix=abs_prefix,
        skip_missing=True,
    )
    guard["tier"] = tier
    guard["checked_keys"] = sorted(new_filtered.keys())
    guard["baseline_keys_not_run"] = sorted(set(base_scores.keys()) - set(new_filtered.keys()))
    return guard
