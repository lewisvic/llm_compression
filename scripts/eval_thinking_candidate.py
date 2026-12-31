#!/usr/bin/env python
"""Compress a Qwen3.5 model in-memory and evaluate with official thinking mode (FastQwen35Engine).

Combines the harness compression pipeline (`harness.stages`, `harness.pipeline`)
with the fast continuous-batching thinking-mode evaluator (`scripts/fast_eval_thinking.py`),
reporting honest storage accounting and tiered guardrails against a thinking-mode baseline.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from harness import stages as st
from harness.guardrails import compute_guardrail
from harness.pipeline import (
    _default_distill_targets,
    load_model_for_compression,
    load_tokenizer,
    resolve_stages,
    save_compressed_checkpoint,
)
import fast_eval_thinking as fet


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--stages", required=True, help="JSON array or stage spec string")
    p.add_argument("--output", required=True)
    p.add_argument("--save-checkpoint", default=None)
    p.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    p.add_argument("--benchmarks", default="mmlu_pro")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--mmlu-file", default="mmlu_pro_100.jsonl")
    p.add_argument("--livebench-file", default="livebench_100.jsonl")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=16384)
    p.add_argument("--mmlu-max-new-tokens", type=int, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--baseline-json", required=True)
    p.add_argument("--guardrail-tier", default="tier1", choices=["tier1", "mmlu_only", "strict"])
    p.add_argument("--max-relative-drop", type=float, default=None)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--calib-file", default=None)
    p.add_argument("--calib-batches", type=int, default=64)
    p.add_argument("--calib-batch-size", type=int, default=8)
    p.add_argument("--no-calib", action="store_true")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--presence-penalty", type=float, default=1.5)
    p.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--no-cuda-graph", action="store_true")
    args = p.parse_args(argv)

    t0 = time.time()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "models" / ".hf_home"))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    print(f"[cand-think] loading {args.model} on {args.device} ...", flush=True)
    model = load_model_for_compression(
        args.model, dtype=args.dtype, device_map=args.device, attn_implementation=None
    )
    tokenizer = load_tokenizer(args.model)
    model.eval()
    base_acct = st.account_model(model)

    # Calibration context (disjoint from eval splits).
    batches = []
    context = {}
    if not args.no_calib and args.calib_batches > 0:
        calib_path = args.calib_file or str(Path(args.data_dir) / "calib_heldout.pt")
        calib = torch.load(calib_path, weights_only=True)
        need = args.calib_batches * args.calib_batch_size
        if calib.shape[0] < need:
            reps = (need + calib.shape[0] - 1) // calib.shape[0]
            calib = calib.repeat(reps, 1)
        calib = calib[:need]
        batches = [
            calib[i * args.calib_batch_size : (i + 1) * args.calib_batch_size].to(args.device)
            for i in range(args.calib_batches)
        ]
        context["calibration_batches"] = batches

    stage_list = resolve_stages(None, args.stages)
    distill_targets = _default_distill_targets(model, stage_list)
    if distill_targets and batches:
        context["teacher_targets"] = st.collect_layer_outputs(
            model, batches, distill_targets, storage_dtype=torch.float32
        )

    rec_cfgs = [
        s.get("cfg", {})
        for s in stage_list
        if s.get("stage") in ("recover", "recover_scales", "distill_scales")
    ]
    if rec_cfgs and batches:
        from harness.interventions import collect_recovery_teacher

        max_tb = max(int(c.get("max_teacher_batches", len(batches))) for c in rec_cfgs)
        topk = max(int(c.get("teacher_topk", 256)) for c in rec_cfgs)
        t_tr = time.time()
        context["recovery_teacher"] = collect_recovery_teacher(
            model, batches[:max_tb], topk=topk
        )
        print(
            f"[cand-think] collected recovery teacher on {len(batches[:max_tb])} batches in {time.time()-t_tr:.1f}s",
            flush=True,
        )

    stage_reports = []
    for spec in stage_list:
        name = spec["stage"]
        cfg = dict(spec.get("cfg", {}))
        print(f"[cand-think] stage {name} cfg_keys={sorted(cfg.keys())}", flush=True)
        ts = time.time()
        rep = st.run_stage(model, batches, name, cfg, context=context)
        for mod in model.modules():
            if hasattr(mod, "invalidate_cache"):
                mod.invalidate_cache()
        summary = {
            "stage": name,
            "config": cfg,
            "elapsed_s": rep.get("elapsed_s", time.time() - ts),
            "mean_rel_frob_error": rep.get("mean_rel_frob_error"),
            "lattice_modules": rep.get("lattice_modules"),
            "quantized_modules": rep.get("quantized_modules"),
            "pruned_layers": rep.get("pruned_layers"),
            "steps_run": rep.get("steps_run"),
            "initial": rep.get("initial"),
            "final": rep.get("final"),
        }
        stage_reports.append(summary)
        print(
            f"[cand-think] stage {name} done in {summary['elapsed_s']:.1f}s",
            flush=True,
        )

    # Free calibration & teacher tensors before evaluation KV-cache allocation.
    context.clear()
    batches.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    checkpoint_info = None
    if args.save_checkpoint:
        for mod in model.modules():
            if hasattr(mod, "invalidate_cache"):
                mod.invalidate_cache()
        saved_manifest = save_compressed_checkpoint(
            model, args.save_checkpoint, extra={"stages": stage_list}
        )
        checkpoint_info = {
            "dir": args.save_checkpoint,
            "state_dict_file_bytes": saved_manifest.get("state_dict_file_bytes"),
            "accounting_stored_bytes": saved_manifest.get("accounting", {}).get("stored_bytes"),
            "accounting_stored_params": saved_manifest.get("accounting", {}).get("stored_params"),
        }
        print(
            f"[cand-think] saved checkpoint to {args.save_checkpoint} "
            f"(bytes={checkpoint_info['state_dict_file_bytes']})",
            flush=True,
        )

    acct = st.account_model(model)
    final_summary = st.summarize_accounting(acct, base_acct)
    print(
        f"[cand-think] accounting: stored={final_summary['current_bytes']/1e9:.3f}GB "
        f"({1.0/max(final_summary['byte_ratio'],1e-9):.2f}x smaller, "
        f"{final_summary['bits_per_original_param']:.2f} b/orig_param), "
        f"params={final_summary['current_params']/1e9:.3f}B "
        f"({1.0/max(final_summary['param_ratio'],1e-9):.2f}x fewer)",
        flush=True,
    )

    with open(args.baseline_json) as f:
        base_raw = json.load(f)

    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    results = {}
    for b in benchmarks:
        max_nt = (
            args.mmlu_max_new_tokens
            if (b == "mmlu_pro" and args.mmlu_max_new_tokens is not None)
            else args.max_new_tokens
        )
        print(
            f"[cand-think] evaluating {b} (thinking={args.enable_thinking}, B={args.batch_size}, max_new={max_nt}) ...",
            flush=True,
        )
        results[b] = fet.evaluate_benchmark_fast(
            benchmark=b,
            model=model,
            tokenizer=tokenizer,
            data_dir=Path(args.data_dir),
            limit=args.limit,
            batch_size=args.batch_size,
            max_new_tokens=max_nt,
            seed=args.seed,
            enable_thinking=args.enable_thinking,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=args.presence_penalty,
            data_file=args.mmlu_file if b == "mmlu_pro" else args.livebench_file,
            use_cuda_graph=not args.no_cuda_graph,
            verbose=True,
        )

    scores = {}
    if "mmlu_pro" in results:
        scores["mmlu_pro"] = float(results["mmlu_pro"]["accuracy"])
    if "livebench" in results:
        scores["livebench"] = float(results["livebench"]["accuracy"])
        for cat, v in (results["livebench"].get("by_category") or {}).items():
            scores[f"livebench/{cat}"] = float(v["accuracy"])

    guard = compute_guardrail(
        base_raw,
        scores,
        tier=args.guardrail_tier,
        max_relative_drop=args.max_relative_drop,
    )

    output = {
        "metadata": {
            "model": args.model,
            "stages": stage_list,
            "benchmarks": benchmarks,
            "limit": args.limit,
            "mmlu_file": args.mmlu_file,
            "livebench_file": args.livebench_file,
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "enable_thinking": args.enable_thinking,
            "sampling": {
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "presence_penalty": args.presence_penalty,
            },
            "elapsed_s": time.time() - t0,
            "peak_vram_gb": torch.cuda.max_memory_allocated() / (1024**3)
            if torch.cuda.is_available()
            else None,
            "baseline_accounting": {k: v for k, v in base_acct.items() if k != "custom_modules"},
            "final_accounting": {k: v for k, v in acct.items() if k != "custom_modules"},
            "final_accounting_summary": final_summary,
            "stage_reports": stage_reports,
            "checkpoint_info": checkpoint_info,
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        },
        "results": results,
        "overall": {
            b: {
                "count": r["count"],
                "accuracy": r["accuracy"],
                "think_closed_rate": r["think_closed_rate"],
                "token_stats": r["token_stats"],
            }
            for b, r in results.items()
        },
        "scores_flat": scores,
        "guardrail": guard,
        "checkpoint_info": checkpoint_info,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    failed = {k: v for k, v in guard["metrics"].items() if not v["pass"]}
    print(
        f"[cand-think] wrote {out_path} pass={guard['pass']} tier={args.guardrail_tier} "
        f"elapsed={time.time()-t0:.1f}s",
        flush=True,
    )
    print(
        json.dumps(
            {
                "scores_flat": scores,
                "guardrail_pass": guard["pass"],
                "failed_metrics": {
                    k: {"base": v["baseline"], "new": v["new"], "limit": v["limit"]}
                    for k, v in failed.items()
                },
                "accounting": {
                    k: final_summary[k]
                    for k in (
                        "param_ratio",
                        "byte_ratio",
                        "bits_per_original_param",
                        "param_reduction_pct",
                        "byte_reduction_pct",
                    )
                },
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
