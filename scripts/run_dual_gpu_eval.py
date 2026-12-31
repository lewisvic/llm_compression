#!/usr/bin/env python
"""Run FastQwen35Engine evaluation split across 2 GPUs in parallel and merge cleanly.

Splits the benchmark JSONL rows into two shards (even/odd indices for balanced category
distribution), launches scripts/fast_eval_thinking.py on GPU 0 and GPU 1 concurrently,
merges records back in original row order, recomputes overall/by_category/by_task/token
stats, and computes tiered guardrails against --baseline-json.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from harness.guardrails import compute_guardrail


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--benchmark", required=True, choices=["mmlu_pro", "livebench"])
    p.add_argument("--data-file", required=True, help="JSONL filename under data/ or absolute path")
    p.add_argument("--baseline-json", default=None)
    p.add_argument("--guardrail-tier", default="strict", choices=["tier1", "mmlu_only", "strict"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=16384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    data_path = Path(args.data_file)
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / "data" / data_path
    with data_path.open("r", encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]

    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    n_shards = len(gpu_list)
    assert n_shards >= 1

    tmpdir = Path(tempfile.mkdtemp(prefix="dualgpu_eval_"))
    procs = []
    shard_out_paths = []
    shard_indices = []
    for si, gpu in enumerate(gpu_list):
        idxs = list(range(si, len(rows), n_shards))
        shard_indices.append(idxs)
        shard_in = tmpdir / f"shard_{si}.jsonl"
        shard_out = tmpdir / f"out_{si}.json"
        shard_log = tmpdir / f"log_{si}.log"
        shard_out_paths.append((shard_out, shard_log))
        with shard_in.open("w", encoding="utf-8") as f:
            for idx in idxs:
                f.write(json.dumps(rows[idx], ensure_ascii=False) + "\n")
        cmd = [
            sys.executable,
            "-u",
            str(PROJECT_ROOT / "scripts" / "fast_eval_thinking.py"),
            "--model",
            args.model,
            "--benchmarks",
            args.benchmark,
            "--batch-size",
            str(args.batch_size),
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--device",
            "cuda:0",
            "--seed",
            str(args.seed),
            "--output",
            str(shard_out),
        ]
        if args.checkpoint:
            cmd += ["--checkpoint", args.checkpoint]
        if args.benchmark == "mmlu_pro":
            cmd += ["--mmlu-file", str(shard_in)]
        else:
            cmd += ["--livebench-file", str(shard_in)]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = gpu
        log_f = shard_log.open("w", encoding="utf-8")
        print(f"[dual-eval] launching shard {si} ({len(idxs)} rows) on GPU {gpu} ...", flush=True)
        procs.append((si, gpu, subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT), log_f))

    # Wait for all shards
    rc_bad = False
    for si, gpu, proc, log_f in procs:
        rc = proc.wait()
        log_f.close()
        print(f"[dual-eval] shard {si} (GPU {gpu}) exited rc={rc}", flush=True)
        if rc != 0:
            rc_bad = True
            print(shard_out_paths[si][1].read_text()[-2000:], flush=True)
    if rc_bad:
        raise SystemExit(1)

    # Merge in original row order
    merged_records = [None] * len(rows)
    total_tokens = 0
    max_shard_gen_time = 0.0
    peak_vram = 0.0
    meta_sample = None
    for si, (shard_out, _) in enumerate(shard_out_paths):
        sd = json.loads(shard_out.read_text())
        if meta_sample is None:
            meta_sample = sd.get("metadata", {})
        peak_vram = max(peak_vram, float(sd.get("metadata", {}).get("peak_vram_gb") or 0.0))
        bres = sd["results"][args.benchmark]
        total_tokens += int(bres.get("timing", {}).get("generated_tokens_estimate", 0))
        max_shard_gen_time = max(max_shard_gen_time, float(bres.get("timing", {}).get("generation_time_sec", 0.0)))
        for local_i, orig_i in enumerate(shard_indices[si]):
            merged_records[orig_i] = bres["records"][local_i]

    records = [r for r in merged_records if r is not None]
    overall_acc = sum(r["score"] for r in records) / len(records) if records else 0.0
    by_cat = defaultdict(list)
    by_task = defaultdict(list)
    toks = []
    think_closed = 0
    for r in records:
        if r.get("category") is not None:
            by_cat[str(r["category"])].append(r["score"])
        if args.benchmark == "livebench" and r.get("task"):
            by_task[f"{r['category']}/{r['task']}"].append(r["score"])
        toks.append(int(r.get("num_tokens", 0)))
        if r.get("think_closed"):
            think_closed += 1

    toks_s = sorted(toks)
    n = len(toks_s)
    token_stats = {
        "total": sum(toks_s),
        "mean": float(sum(toks_s) / n) if n else 0.0,
        "median": float(statistics.median(toks_s)) if n else 0.0,
        "p90": float(toks_s[min(n - 1, int(math.ceil(0.9 * n)) - 1)]) if n else 0.0,
        "max": int(toks_s[-1]) if n else 0,
        "min": int(toks_s[0]) if n else 0,
    }
    wall_s = time.perf_counter() - t0
    bres_merged = {
        "benchmark": args.benchmark,
        "data_file": str(data_path),
        "count": len(records),
        "accuracy": overall_acc,
        "think_closed_rate": think_closed / len(records) if records else 0.0,
        "think_closed_count": think_closed,
        "token_stats": token_stats,
        "by_category": {k: {"count": len(v), "accuracy": sum(v) / len(v)} for k, v in sorted(by_cat.items())},
        "records": records,
        "timing": {
            "wall_time_sec": wall_s,
            "max_shard_generation_time_sec": max_shard_gen_time,
            "generated_tokens_estimate": total_tokens,
            "aggregate_tokens_per_sec": total_tokens / max(wall_s, 1e-9),
            "gpus": gpu_list,
        },
    }
    if args.benchmark == "livebench":
        bres_merged["by_task"] = {k: {"count": len(v), "accuracy": sum(v) / len(v)} for k, v in sorted(by_task.items())}

    scores_flat = {}
    if args.benchmark == "mmlu_pro":
        scores_flat["mmlu_pro"] = overall_acc
    else:
        scores_flat["livebench"] = overall_acc
        for cat, v in bres_merged["by_category"].items():
            scores_flat[f"livebench/{cat}"] = float(v["accuracy"])

    guard = None
    if args.baseline_json:
        base_raw = json.loads(Path(args.baseline_json).read_text())
        guard = compute_guardrail(base_raw, scores_flat, tier=args.guardrail_tier)

    out_obj = {
        "metadata": {
            **(meta_sample or {}),
            "model": args.model,
            "checkpoint": args.checkpoint,
            "benchmarks": [args.benchmark],
            "gpus": gpu_list,
            "wall_time_sec": wall_s,
            "peak_vram_gb": peak_vram,
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        },
        "results": {args.benchmark: bres_merged},
        "overall": {
            args.benchmark: {
                "count": len(records),
                "accuracy": overall_acc,
                "think_closed_rate": bres_merged["think_closed_rate"],
                "token_stats": token_stats,
                "aggregate_tokens_per_sec": bres_merged["timing"]["aggregate_tokens_per_sec"],
                "wall_time_sec": wall_s,
            }
        },
        "scores_flat": scores_flat,
        "guardrail": guard,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False) + "\n")
    print(f"[dual-eval] wrote {out_path} in {wall_s:.1f}s ({total_tokens/max(wall_s,1e-9):.1f} agg tok/s)", flush=True)
    print(json.dumps({"scores_flat": scores_flat, "guardrail_pass": guard["pass"] if guard else None}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
