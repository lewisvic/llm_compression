"""In-memory compression candidate evaluator (no checkpoint saving).

Loads the original model with baseline-equivalent numerics, applies compression
stages (with held-out calibration batches + teacher targets context), evaluates
the configured quick/tier MMLU-Pro/LiveBench splits, and checks tiered fidelity
guardrails. Final selected configs are rerun through harness.pipeline (or saved
via save_compressed_checkpoint) and evaluated with harness.eval_compressed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness import stages as st
from harness.pipeline import load_model_for_compression, load_tokenizer, resolve_stages, _default_distill_targets
from harness.eval_compressed import _import_eval_module
from harness.guardrails import compute_guardrail


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--stages", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--save-checkpoint", default=None, help="Optional directory to save compressed checkpoint via save_compressed_checkpoint")
    p.add_argument("--data-dir", default=str(Path(__file__).resolve().parent.parent / "data"))
    p.add_argument("--benchmarks", default="mmlu_pro,livebench")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--mmlu-file", default=None, help="MMLU JSONL under --data-dir (or EVAL_MMLU_FILE)")
    p.add_argument("--livebench-file", default=None, help="LiveBench JSONL under --data-dir (or EVAL_LB_FILE)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--mmlu-max-new-tokens", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--baseline-json", required=True)
    p.add_argument("--guardrail-tier", default="tier1", choices=["tier1", "mmlu_only", "strict"])
    p.add_argument("--max-relative-drop", type=float, default=None,
                   help="Optional override for MMLU relative drop (LiveBench keeps tier policy unless strict).")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--calib-file", default=None, help="Pre-tokenized calibration tensor .pt (default data/calib_heldout.pt)")
    p.add_argument("--calib-batches", type=int, default=64, help="Number of calibration batches of shape (calib-batch-size, 256)")
    p.add_argument("--calib-batch-size", type=int, default=8)
    p.add_argument("--no-calib", action="store_true")
    args = p.parse_args(argv)

    t0 = time.time()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()

    # Baseline-equivalent load: no device_map kwarg to from_pretrained (avoids hub kernels).
    model = load_model_for_compression(args.model, dtype=args.dtype, device_map=args.device,
                                      attn_implementation=None)
    tokenizer = load_tokenizer(args.model)
    model.eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.eos_token_id = tokenizer.eos_token_id
    base_acct = st.account_model(model)

    # Calibration context (disjoint from evaluation splits).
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
        seq_len = calib.shape[1]
        batches = [calib[i * args.calib_batch_size:(i + 1) * args.calib_batch_size].to(args.device)
                   for i in range(args.calib_batches)]
        context["calibration_batches"] = batches

    stage_list = resolve_stages(None, args.stages)
    distill_targets = _default_distill_targets(model, stage_list)
    if distill_targets and batches:
        context["teacher_targets"] = st.collect_layer_outputs(model, batches, distill_targets, storage_dtype=torch.float32)

    rec_cfgs = [s.get("cfg", {}) for s in stage_list if s.get("stage") in ("recover", "recover_scales", "distill_scales")]
    if rec_cfgs and batches:
        from harness.interventions import collect_recovery_teacher
        max_tb = max(int(c.get("max_teacher_batches", len(batches))) for c in rec_cfgs)
        topk = max(int(c.get("teacher_topk", 256)) for c in rec_cfgs)
        t_tr = time.time()
        context["recovery_teacher"] = collect_recovery_teacher(model, batches[:max_tb], topk=topk)
        print(f"[search] collected recovery teacher targets on {len(batches[:max_tb])} batches in {time.time()-t_tr:.1f}s", flush=True)

    stage_reports = []
    for spec in stage_list:
        name = spec["stage"]
        cfg = dict(spec.get("cfg", {}))
        print(f"[search] stage {name} cfg={cfg}", flush=True)
        ts = time.time()
        rep = st.run_stage(model, batches, name, cfg, context=context)
        for mod in model.modules():
            if hasattr(mod, "invalidate_cache"):
                mod.invalidate_cache()
        summary = {
            "stage": name, "config": cfg,
            "elapsed_s": rep.get("elapsed_s", time.time() - ts),
            "mean_rel_frob_error": rep.get("mean_rel_frob_error"),
            "quantized_modules": rep.get("quantized_modules"),
            "lattice_modules": rep.get("lattice_modules"),
            "vq_modules": rep.get("vq_modules"),
            "factorized_modules": rep.get("factorized_modules"),
            "stage_key": rep.get("stage"),
        }
        stage_reports.append(summary)
        print(f"[search] stage done in {summary['elapsed_s']:.1f}s: {summary}", flush=True)

    checkpoint_info = None
    if args.save_checkpoint:
        from harness.pipeline import save_compressed_checkpoint
        for mod in model.modules():
            if hasattr(mod, "invalidate_cache"):
                mod.invalidate_cache()
        saved_manifest = save_compressed_checkpoint(model, args.save_checkpoint, extra={"stages": stage_list})
        checkpoint_info = {
            "dir": args.save_checkpoint,
            "state_dict_file_bytes": saved_manifest.get("state_dict_file_bytes"),
            "accounting_stored_bytes": saved_manifest.get("accounting", {}).get("stored_bytes"),
            "accounting_stored_params": saved_manifest.get("accounting", {}).get("stored_params"),
        }
        print(f"[search] saved checkpoint to {args.save_checkpoint} (state_dict bytes={checkpoint_info['state_dict_file_bytes']})", flush=True)

    acct = st.account_model(model)
    with open(args.baseline_json) as f:
        base_raw = json.load(f)
    final_summary = st.summarize_accounting(acct, base_acct)

    ev = _import_eval_module()
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    results = {}
    for b in benchmarks:
        print(f"[search] evaluating {b} ...", flush=True)
        results[b] = ev.evaluate_benchmark(
            b, model, tokenizer, args.device, Path(args.data_dir), args.limit,
            args.batch_size,
            args.mmlu_max_new_tokens if b == "mmlu_pro" else args.max_new_tokens,
            args.seed, enable_thinking=False,
            data_file=args.mmlu_file if b == "mmlu_pro" else args.livebench_file,
        )
    output = {
        "metadata": {
            "model": args.model,
            "stages": stage_list,
            "benchmarks": benchmarks,
            "limit": args.limit,
            "mmlu_file": args.mmlu_file or os.environ.get("EVAL_MMLU_FILE"),
            "livebench_file": args.livebench_file or os.environ.get("EVAL_LB_FILE"),
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "mmlu_max_new_tokens": args.mmlu_max_new_tokens,
            "elapsed_s": time.time() - t0,
            "peak_vram_gb": torch.cuda.max_memory_allocated() / (1024 ** 3),
            "baseline_accounting": {k: v for k, v in base_acct.items() if k != "custom_modules"},
            "final_accounting": {k: v for k, v in acct.items() if k != "custom_modules"},
            "final_accounting_summary": final_summary,
            "stage_reports": stage_reports,
            "checkpoint_info": checkpoint_info,
        },
        "results": results,
        "overall": {b: {"count": r["count"], "accuracy": r["accuracy"]} for b, r in results.items()},
        "checkpoint_info": checkpoint_info,
    }
    scores = {}
    if "mmlu_pro" in results:
        scores["mmlu_pro"] = float(results["mmlu_pro"]["accuracy"])
    if "livebench" in results:
        scores["livebench"] = float(results["livebench"]["accuracy"])
        for cat, v in (results["livebench"].get("by_category") or {}).items():
            scores[f"livebench/{cat}"] = float(v["accuracy"])
    output["scores_flat"] = scores
    guard = compute_guardrail(base_raw, scores, tier=args.guardrail_tier,
                              max_relative_drop=args.max_relative_drop)
    output["guardrail"] = guard
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    failed = {k: v for k, v in guard["metrics"].items() if not v["pass"]}
    print(f"[search] wrote {out_path} pass={guard['pass']} tier={args.guardrail_tier} elapsed={time.time()-t0:.1f}s", flush=True)
    print(json.dumps({"scores_flat": scores, "guardrail_pass": guard["pass"],
                      "failed_metrics": {k: {"base": v["baseline"], "new": v["new"], "limit": v["limit"]} for k, v in failed.items()},
                      "accounting": {k: final_summary[k] for k in ("param_ratio", "byte_ratio", "bits_per_original_param", "param_reduction_pct", "byte_reduction_pct")}}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
