"""Evaluate a harness-compressed checkpoint with scripts/eval_benchmarks.py.

The compressed checkpoint contains custom modules (FactorizedLinear,
SparseLinear, VQLinear) that stock AutoModel cannot instantiate, so this script
loads it through harness.pipeline.load_compressed_checkpoint and reuses the
benchmark scoring/generation functions in scripts/eval_benchmarks.py read-only.

Example:
  python -m harness.eval_compressed \
      --checkpoint results/fast_run/checkpoint \
      --model-dir models/Qwen3.5-4B \
      --benchmarks mmlu_pro,livebench --limit 100 --device cuda:0 \
      --output results/fast_run/compressed_eval.json \
      --baseline-json results/baseline_eval.json --guardrail
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from . import stages as st
from .model_utils import get_text_model
from .pipeline import load_compressed_checkpoint


def _import_eval_module():
    root = Path(__file__).resolve().parent.parent
    path = root / "scripts" / "eval_benchmarks.py"
    if not path.exists():
        raise FileNotFoundError(f"evaluator not found: {path}")
    spec = importlib.util.spec_from_file_location("eval_benchmarks", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scores_from_eval_output(obj: Dict[str, Any]) -> Dict[str, float]:
    """Extract overall MMLU-Pro + LiveBench overall + each LiveBench category."""
    results = obj.get("results", obj)
    out: Dict[str, float] = {}
    if "mmlu_pro" in results and isinstance(results["mmlu_pro"], dict):
        if "accuracy" in results["mmlu_pro"]:
            out["mmlu_pro"] = float(results["mmlu_pro"]["accuracy"])
    if "livebench" in results and isinstance(results["livebench"], dict):
        lb = results["livebench"]
        if "accuracy" in lb:
            out["livebench"] = float(lb["accuracy"])
        for cat, v in (lb.get("by_category") or {}).items():
            if isinstance(v, dict) and "accuracy" in v:
                out[f"livebench/{cat}"] = float(v["accuracy"])
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="Compressed checkpoint directory")
    p.add_argument("--model-dir", required=True, help="Original model dir for tokenizer/generation config")
    p.add_argument("--tokenizer", default=None, help="Tokenizer dir (default: --model-dir)")
    p.add_argument("--benchmarks", default="mmlu_pro,livebench")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--data-dir", default=str(Path(__file__).resolve().parent.parent / "data"))
    p.add_argument("--output", default=None)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--mmlu-max-new-tokens", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"])
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--baseline-json", default=None)
    p.add_argument("--max-relative-drop", type=float, default=None,
                   help="Override default MMLU relative drop for the guardrail tier.")
    p.add_argument("--guardrail", action="store_true")
    p.add_argument("--guardrail-tier", default="tier1", choices=["tier1", "mmlu_only", "strict"])
    p.add_argument("--mmlu-file", default=None, help="MMLU JSONL filename under --data-dir (or EVAL_MMLU_FILE).")
    p.add_argument("--livebench-file", default=None, help="LiveBench JSONL filename under --data-dir (or EVAL_LB_FILE).")
    args = p.parse_args(argv)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    dt = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
          "float16": torch.float16, "fp16": torch.float16,
          "float32": torch.float32, "fp32": torch.float32}[args.dtype]
    print(f"[eval-compressed] loading checkpoint {args.checkpoint}", flush=True)
    t0 = time.perf_counter()
    model = load_compressed_checkpoint(args.checkpoint, device=args.device, dtype=dt)
    load_time = time.perf_counter() - t0
    print(f"[eval-compressed] loaded in {load_time:.1f}s", flush=True)

    from transformers import AutoTokenizer
    tok_dir = args.tokenizer or args.model_dir
    tokenizer = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(model, "generation_config", None) is not None:
        try:
            model.generation_config.pad_token_id = tokenizer.pad_token_id
            model.generation_config.eos_token_id = tokenizer.eos_token_id
        except Exception:
            pass

    ev = _import_eval_module()
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    if "all" in benchmarks:
        benchmarks = ["mmlu_pro", "livebench"]
    data_dir = Path(args.data_dir)
    results: Dict[str, Any] = {}
    for b in benchmarks:
        print(f"[eval-compressed] evaluating {b} ...", flush=True)
        results[b] = ev.evaluate_benchmark(
            b, model, tokenizer, args.device, data_dir, args.limit,
            args.batch_size,
            args.mmlu_max_new_tokens if b == "mmlu_pro" else args.max_new_tokens,
            args.seed,
            enable_thinking=args.enable_thinking,
            data_file=args.mmlu_file if b == "mmlu_pro" else args.livebench_file,
        )

    peak_vram = allocated = None
    if torch.cuda.is_available():
        try:
            peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
            allocated = torch.cuda.memory_allocated() / (1024 ** 3)
        except Exception:
            pass
    total_tokens = sum(r.get("timing", {}).get("generated_tokens_estimate", 0) for r in results.values())
    total_gen_time = sum(r.get("timing", {}).get("generation_time_sec", 0.0) for r in results.values())
    output: Dict[str, Any] = {
        "metadata": {
            "checkpoint": args.checkpoint,
            "model_dir": args.model_dir,
            "benchmarks": benchmarks,
            "limit": args.limit,
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
            "mmlu_max_new_tokens": args.mmlu_max_new_tokens,
            "mmlu_file": args.mmlu_file or os.environ.get("EVAL_MMLU_FILE"),
            "livebench_file": args.livebench_file or os.environ.get("EVAL_LB_FILE"),
            "batch_size": args.batch_size,
            "device": args.device,
            "dtype": args.dtype,
            "enable_thinking": args.enable_thinking,
            "greedy_decoding": True,
            "model_load_time_sec": load_time,
            "generated_tokens_estimate": total_tokens,
            "generation_time_sec": total_gen_time,
            "tokens_per_sec": total_tokens / total_gen_time if total_gen_time > 0 else 0.0,
            "peak_vram_gb": peak_vram,
            "vram_allocated_gb": allocated,
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        },
        "results": results,
        "overall": {b: {"count": r["count"], "accuracy": r["accuracy"]} for b, r in results.items()},
    }
    scores = scores_from_eval_output(output)
    output["scores_flat"] = scores

    if args.guardrail:
        if not args.baseline_json:
            raise SystemExit("--guardrail requires --baseline-json")
        with open(args.baseline_json, "r", encoding="utf-8") as f:
            baseline_raw = json.load(f)
        from .guardrails import compute_guardrail
        guard = compute_guardrail(baseline_raw, scores, tier=args.guardrail_tier,
                                  max_relative_drop=args.max_relative_drop)
        output["guardrail"] = guard
        print(json.dumps(guard, indent=2))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
        print(f"[eval-compressed] wrote {out_path}")
    print(json.dumps({"overall": output["overall"], "scores_flat": scores}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
