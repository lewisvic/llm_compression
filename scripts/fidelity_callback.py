"""Pipeline fidelity callback: evaluate MMLU-Pro quick split on current model."""
import sys
from pathlib import Path
import torch
from transformers import AutoTokenizer

sys.path.insert(0, "/workspace/qwen_compression")
from scripts import eval_benchmarks as eb

import os
_TOK = None
_TOK_DIR = None

def _resolve_tok_dir(model):
    env_dir = os.environ.get("FIDELITY_MODEL_DIR")
    if env_dir and Path(env_dir).exists():
        return env_dir
    cfg_name = getattr(getattr(model, "config", None), "_name_or_path", "") or ""
    if cfg_name and Path(cfg_name).exists():
        return cfg_name
    for cand in ("Qwen3.5-9B", "Qwen3.5-4B"):
        p = Path("/workspace/qwen_compression/models") / cand
        if p.exists() and cand in cfg_name:
            return str(p)
    return "/workspace/qwen_compression/models/Qwen3.5-4B"

def mmlu_dev(model, stage=None, report=None):
    global _TOK, _TOK_DIR
    tok_dir = _resolve_tok_dir(model)
    if _TOK is None or _TOK_DIR != tok_dir:
        _TOK = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
        _TOK.padding_side = "left"
        if _TOK.pad_token_id is None:
            _TOK.pad_token = _TOK.eos_token
        _TOK_DIR = tok_dir
    dev = next(model.parameters()).device
    dev_str = str(dev)
    batch = int(os.environ.get("FIDELITY_BATCH_SIZE", "8"))
    mmlu_file = os.environ.get("EVAL_MMLU_FILE")
    res = eb.evaluate_benchmark(
        "mmlu_pro", model, _TOK, dev_str,
        Path("/workspace/qwen_compression/data"),
        None, batch, 32, 42, False,
        data_file=mmlu_file,
    )
    print(f"[fidelity] tokenizer={tok_dir} batch={batch}", flush=True)
    acc = float(res["accuracy"])
    print(f"[fidelity] {stage}: mmlu_pro_100={acc:.4f}", flush=True)
    return {"mmlu_pro": {"accuracy": acc}}
