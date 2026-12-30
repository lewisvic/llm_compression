"""Build held-out calibration token tensor strictly disjoint from ALL eval splits.

Excludes questions/IDs from:
  - data/mmlu_pro_100.jsonl      (quick MMLU baseline)
  - data/mmlu_pro_2000.jsonl     (tier-1 MMLU split)
  - data/livebench_100.jsonl     (quick LiveBench baseline)
  - data/livebench_200.jsonl     (tier-1 LiveBench split)

Output: data/calib_heldout.pt (int64 tensor [N, seq_len]) + data/CALIBRATION.json manifest.
Never uses ground-truth answers: prompts are user turns chat-templated with enable_thinking=False.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "models" / "Qwen3.5-4B"))
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--max-seq", type=int, default=1024)
    p.add_argument("--n-mmlu", type=int, default=1100)
    p.add_argument("--n-lb", type=int, default=900)
    p.add_argument("--target-tokens", type=int, default=450_000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--output", default=str(ROOT / "data" / "calib_heldout.pt"))
    args = p.parse_args()

    import sys
    sys.path.insert(0, str(ROOT))
    from harness.pipeline import load_tokenizer

    data = ROOT / "data"
    mmlu_pool = load_jsonl(data / "mmlu_pro_test.jsonl")
    lb_pool = load_jsonl(data / "livebench_test_all.jsonl")
    m100 = load_jsonl(data / "mmlu_pro_100.jsonl")
    m2000 = load_jsonl(data / "mmlu_pro_2000.jsonl") if (data / "mmlu_pro_2000.jsonl").exists() else []
    l100 = load_jsonl(data / "livebench_100.jsonl")
    l200 = load_jsonl(data / "livebench_200.jsonl") if (data / "livebench_200.jsonl").exists() else []

    ex_mmlu_ids = {str(r.get("question_id")) for r in (m100 + m2000)}
    ex_mmlu_q = {r["question"] for r in (m100 + m2000)}
    ex_lb_ids = {str(r.get("question_id")) for r in (l100 + l200)}

    mmlu_pool = [r for r in mmlu_pool if str(r.get("question_id")) not in ex_mmlu_ids and r["question"] not in ex_mmlu_q]
    lb_pool = [r for r in lb_pool if str(r.get("question_id")) not in ex_lb_ids]

    rng = random.Random(args.seed)
    rng.shuffle(mmlu_pool)
    rng.shuffle(lb_pool)
    mmlu_pool = mmlu_pool[: args.n_mmlu]
    lb_pool = lb_pool[: args.n_lb]

    tok = load_tokenizer(args.model)
    eos = tok.eos_token_id
    texts = []
    for r in mmlu_pool:
        opts = r.get("options", [])
        prompt = r["question"] + ("\n" + "\n".join(opts) if opts and isinstance(opts[0], str) else "")
        msgs = [{"role": "user", "content": prompt}]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        texts.append(s)
    for r in lb_pool:
        turns = r.get("turns") or [r.get("prompt", "")]
        msgs = [{"role": "user", "content": turns[0]}]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        texts.append(s)

    rng.shuffle(texts)
    chunks = []
    total_tokens = 0
    for s in texts:
        ids = tok.encode(s, add_special_tokens=False, truncation=True, max_length=args.max_seq)
        ids = list(ids) + ([eos] if eos is not None else [])
        for i in range(0, len(ids) - args.seq_len + 1, args.seq_len):
            chunks.append(ids[i : i + args.seq_len])
            total_tokens += args.seq_len
        if total_tokens >= args.target_tokens and len(chunks) >= 1500:
            break

    tensor = torch.tensor(chunks, dtype=torch.long)
    out_path = Path(args.output)
    torch.save(tensor, out_path)
    manifest = {
        "file": str(out_path.relative_to(ROOT)),
        "shape": list(tensor.shape),
        "total_tokens": int(tensor.numel()),
        "seq_len": args.seq_len,
        "seed": args.seed,
        "excluded_eval_files": [
            "data/mmlu_pro_100.jsonl", "data/mmlu_pro_2000.jsonl",
            "data/livebench_100.jsonl", "data/livebench_200.jsonl",
        ],
        "excluded_mmlu_questions": len(ex_mmlu_q),
        "excluded_lb_ids": len(ex_lb_ids),
        "n_mmlu_prompts_used": len(mmlu_pool),
        "n_lb_prompts_pool": len(lb_pool),
        "packing": "contiguous non-overlapping seq_len slices from chat-templated user prompts (enable_thinking=False), EOS-terminated per prompt",
    }
    (data / "CALIBRATION.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("shape", "total_tokens", "excluded_mmlu_questions", "excluded_lb_ids")}, indent=2))


if __name__ == "__main__":
    main()
