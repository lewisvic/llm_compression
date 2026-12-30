"""Run tier baseline on 2 GPUs (MMLU on one GPU, LiveBench on the other) and merge.

Keeping each benchmark whole on one GPU preserves exact batch composition vs a
single-GPU sequential run (greedy decoding per batch is deterministic).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.guardrails import extract_scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mmlu-file", default="mmlu_pro_2000.jsonl")
    p.add_argument("--livebench-file", default="livebench_200.jsonl")
    p.add_argument("--batch-size", type=int, default=8, help="Batch size for 4B; use 4 for 9B (or set per-bench below).")
    p.add_argument("--mmlu-batch-size", type=int, default=None)
    p.add_argument("--lb-batch-size", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--mmlu-max-new-tokens", type=int, default=32)
    p.add_argument("--log-prefix", default=None)
    args = p.parse_args()

    mbs = args.mmlu_batch_size or args.batch_size
    lbs = args.lb_batch_size or args.batch_size
    lp = args.log_prefix or (str(args.output).replace(".json", ""))
    os.makedirs(Path(lp).parent, exist_ok=True)

    jobs = [
        ("mmlu_pro", 0, mbs, args.mmlu_file, lp + "_mmlu.json", lp + "_mmlu.log"),
        ("livebench", 1, lbs, args.livebench_file, lp + "_lb.json", lp + "_lb.log"),
    ]
    env_base = os.environ.copy()
    env_base["HF_HOME"] = str(ROOT / "models" / ".hf_home")
    env_base["TOKENIZERS_PARALLELISM"] = "false"
    tok_path = Path("/root/.hf_token")
    if tok_path.exists():
        env_base["HF_TOKEN"] = tok_path.read_text().strip()

    procs = []
    t0 = time.time()
    for bench, gpu, bs, f, outj, logf in jobs:
        cmd = [
            sys.executable, "-u", str(ROOT / "scripts" / "eval_benchmarks.py"),
            "--model", args.model,
            "--benchmarks", bench,
            "--device", "cuda:0",
            "--batch-size", str(bs),
            "--max-new-tokens", str(args.max_new_tokens),
            "--mmlu-max-new-tokens", str(args.mmlu_max_new_tokens),
            "--seed", "42",
            "--dtype", "bfloat16",
            "--output", str(outj),
        ]
        if bench == "mmlu_pro":
            cmd += ["--mmlu-file", f]
        else:
            cmd += ["--livebench-file", f]
        env = dict(env_base, CUDA_VISIBLE_DEVICES=str(gpu))
        fh = open(logf, "w")
        print(f"[tier-baseline] launching {bench} on physical GPU {gpu} -> {outj}", flush=True)
        procs.append((bench, subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT), fh, outj, logf))

    exit_codes = {}
    for bench, proc, fh, _, _ in procs:
        rc = proc.wait()
        exit_codes[bench] = rc
        fh.close()
        print(f"[tier-baseline] {bench} finished rc={rc} in {time.time()-t0:.1f}s", flush=True)
    if any(rc != 0 for rc in exit_codes.values()):
        raise SystemExit(f"baseline shard(s) failed: {exit_codes}")

    parts = {bench: json.loads(Path(outj).read_text()) for bench, _, _, outj, _ in procs}
    m_part = parts["mmlu_pro"]
    l_part = parts["livebench"]
    results = {**m_part["results"], **l_part["results"]}
    scores_flat = extract_scores({"results": results})
    total_tokens = sum(r.get("timing", {}).get("generated_tokens_estimate", 0) for r in results.values())
    total_gen_time = sum(r.get("timing", {}).get("generation_time_sec", 0.0) for r in results.values())
    combined = {
        "metadata": {
            "model": args.model,
            "benchmarks": ["mmlu_pro", "livebench"],
            "limit": None,
            "mmlu_file": args.mmlu_file,
            "livebench_file": args.livebench_file,
            "data_dir": str(ROOT / "data"),
            "seed": 42,
            "max_new_tokens": args.max_new_tokens,
            "mmlu_max_new_tokens": args.mmlu_max_new_tokens,
            "batch_size_mmlu": mbs,
            "batch_size_lb": lbs,
            "greedy_decoding": True,
            "enable_thinking": False,
            "parallel_shards": {"mmlu_pro": "gpu0", "livebench": "gpu1"},
            "wall_time_sec": time.time() - t0,
            "generation_time_sec": total_gen_time,
            "generated_tokens_estimate": total_tokens,
            "tokens_per_sec": total_tokens / total_gen_time if total_gen_time > 0 else 0.0,
            "peak_vram_gb_mmlu_shard": m_part["metadata"].get("peak_vram_gb"),
            "peak_vram_gb_lb_shard": l_part["metadata"].get("peak_vram_gb"),
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "results": results,
        "overall": {b: {"count": r["count"], "accuracy": r["accuracy"]} for b, r in results.items()},
        "scores_flat": scores_flat,
    }
    Path(args.output).write_text(json.dumps(combined, indent=2, ensure_ascii=False) + "\n")
    print(f"[tier-baseline] wrote merged {args.output} in {time.time()-t0:.1f}s wall")
    print(json.dumps(scores_flat, indent=2))


if __name__ == "__main__":
    main()
