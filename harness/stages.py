"""Compression stages, calibration data handling, accounting and guardrails."""
from __future__ import annotations

import json
import math
import os
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from . import interventions as iv
from .model_utils import (
    find_decoder_layers,
    find_eligible_linears,
    find_mlp_modules,
    forward_text_hidden,
    get_module_by_name,
    get_text_model,
    logits_from_hidden,
    set_module_by_name,
)


# ---------------------------------------------------------------------------
# Calibration corpus loading / tokenization
# ---------------------------------------------------------------------------

BUILTIN_CORPUS = [
    "The scientific method is a systematic approach to understanding the natural world through observation, hypothesis formation, experimentation, and analysis of evidence.",
    "A transformer language model processes a sequence of tokens by alternating attention layers with feed-forward networks. Each token is projected into a high-dimensional vector space.",
    "In mathematics, prime numbers are integers greater than one that have no positive divisors other than one and themselves. The fundamental theorem of arithmetic states that every integer greater than one factors uniquely into primes.",
    "When writing reliable software, engineers decompose a system into modules with clear interfaces, test each component with small inputs, and validate behavior on realistic scenarios.",
    "The history of computing includes mechanical calculators, vacuum-tube machines, integrated circuits, and modern parallel processors. Storage hierarchies balance speed, capacity, and cost.",
    "Question: If a train travels at 60 kilometers per hour for 2.5 hours, how far does it go? Answer: 150 kilometers.",
    "Python dictionaries map keys to values and preserve insertion order. Lists are mutable sequences, while tuples are immutable and can be hashed when all their elements are hashable.",
    "Photosynthesis converts light energy into chemical energy. Plants absorb carbon dioxide and water, produce glucose and oxygen, and store energy in chemical bonds.",
    "A balanced diet includes carbohydrates, proteins, fats, vitamins, minerals, and water. Exercise improves cardiovascular health, strength, and mental well-being.",
    "The ocean covers more than two thirds of Earth's surface and plays a central role in regulating climate by absorbing heat and carbon dioxide.",
    "Economic markets coordinate buyers and sellers through prices. In competitive markets, supply and demand determine equilibrium quantities and prices.",
    "The Constitution of the United States establishes a federal government with legislative, executive, and judicial branches, each with distinct powers and checks.",
    "Machine learning models minimize a loss function over examples. Regularization methods such as weight decay and dropout reduce overfitting to training data.",
    "During cell division, DNA is replicated and chromosomes are separated so that each daughter cell receives a complete copy of the genetic material.",
    "Analyze the claim: a shorter proof is not always clearer, because clarity depends on the background of the reader and the structure of the argument.",
    "Write a function that computes the greatest common divisor of two integers using the Euclidean algorithm: while b is nonzero, replace (a, b) with (b, a mod b).",
    "The Renaissance was a period of renewed interest in art, literature, and learning in Europe, characterized by innovations in perspective, printing, and anatomy.",
    "Sound waves travel through a medium as pressure oscillations. Their frequency determines pitch, amplitude determines loudness, and wavelength relates to speed.",
    "In a market economy, entrepreneurs combine land, labor, capital, and technology to produce goods and services and bear the risk of losses.",
    "Good explanations state assumptions, give concrete examples, acknowledge uncertainty, and separate observation from interpretation.",
]


def extract_text_from_record(rec: Any) -> str:
    if isinstance(rec, str):
        return rec
    if not isinstance(rec, dict):
        return str(rec)
    parts: List[str] = []
    if "turns" in rec and isinstance(rec["turns"], list):
        parts.extend(str(t) for t in rec["turns"])
    for key in ("prompt", "text", "question", "content", "instruction", "input"):
        if key in rec and rec[key] is not None and not isinstance(rec[key], (dict, list)):
            parts.append(str(rec[key]))
    if "options" in rec and isinstance(rec["options"], list):
        parts.append(" ".join(str(o) for o in rec["options"]))
    if not parts:
        # generic fallback: concatenate scalar string-ish fields
        for k, v in rec.items():
            if isinstance(v, str) and v:
                parts.append(v)
    return "\n".join(parts)


def load_calibration_texts(path: Optional[str] = None, max_records: int = 2000) -> List[str]:
    if not path:
        return list(BUILTIN_CORPUS)
    if not os.path.exists(path):
        raise FileNotFoundError(f"calibration data not found: {path}")
    texts: List[str] = []
    if path.endswith(".jsonl") or path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            if path.endswith(".jsonl"):
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    txt = extract_text_from_record(rec).strip()
                    if txt:
                        texts.append(txt)
                    if len(texts) >= max_records:
                        break
            else:
                data = json.load(f)
                if isinstance(data, dict):
                    data = data.get("data", data.get("examples", [data]))
                for rec in data:
                    txt = extract_text_from_record(rec).strip()
                    if txt:
                        texts.append(txt)
                    if len(texts) >= max_records:
                        break
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line:
                    texts.append(line)
                if len(texts) >= max_records:
                    break
    texts = [t for t in texts if t.strip()]
    if not texts:
        raise ValueError(f"no usable calibration text found in {path}")
    return texts


def prepare_calibration_batches(
    tokenizer,
    texts: Sequence[str],
    seq_len: int = 256,
    num_batches: int = 8,
    batch_size: int = 1,
    seed: int = 0,
) -> List[torch.Tensor]:
    """Tokenize texts, concatenate into a stream and cut fixed-length batches."""
    ids: List[int] = []
    if hasattr(tokenizer, "encode"):
        for t in texts:
            if len(ids) >= num_batches * batch_size * seq_len + 1:
                break
            try:
                enc = tokenizer.encode(t, add_special_tokens=False)
            except TypeError:
                enc = tokenizer.encode(t)
            ids.extend([int(x) for x in enc])
    else:
        raise ValueError("tokenizer must provide encode()")
    need = max(1, num_batches * batch_size * seq_len)
    if not ids:
        eos = getattr(tokenizer, "eos_token_id", 1) or 1
        ids = [int(eos)] * need
    # Repeat corpus if needed.
    while len(ids) < need:
        ids = ids + ids
    g = torch.Generator().manual_seed(seed)
    # Use a deterministic contiguous slice; for diversity we shuffle chunks, not tokens.
    chunks = [ids[i:i + seq_len] for i in range(0, len(ids) - seq_len + 1, seq_len)]
    if len(chunks) < need // seq_len:
        while len(chunks) < need // seq_len:
            chunks = chunks + chunks
    n_take = min(len(chunks), max(1, num_batches * batch_size))
    order = torch.randperm(len(chunks), generator=g)[:n_take].tolist() if seed is not None else list(range(n_take))
    selected = [chunks[i] for i in order]
    batches: List[torch.Tensor] = []
    for i in range(0, len(selected), batch_size):
        grp = selected[i:i + batch_size]
        if len(grp) < batch_size:
            break
        batches.append(torch.tensor(grp, dtype=torch.long))
    return batches


def collect_layer_outputs(
    model: nn.Module,
    input_batches: Sequence[torch.Tensor],
    layer_indices: Sequence[int],
    storage_dtype: torch.dtype = torch.float32,
) -> Dict[int, List[torch.Tensor]]:
    """Run calibration forwards and cache outputs of selected decoder layers."""
    layers = {idx: mod for idx, _, mod in find_decoder_layers(model)}
    wanted = [i for i in layer_indices if i in layers]
    out: Dict[int, List[torch.Tensor]] = {i: [] for i in wanted}
    handles = []
    for idx in wanted:
        def make_hook(i):
            def hook(module, inputs, output):
                o = output[0] if isinstance(output, (tuple, list)) else output
                out[i].append(o.detach().to(device="cpu", dtype=storage_dtype))
            return hook
        handles.append(layers[idx].register_forward_hook(make_hook(idx)))
    try:
        with torch.no_grad():
            for batch in input_batches:
                forward_text_hidden(model, batch)
    finally:
        for h in handles:
            h.remove()
    return out


# ---------------------------------------------------------------------------
# Accounting / measurement
# ---------------------------------------------------------------------------


def account_model(model: nn.Module) -> Dict[str, Any]:
    """Honest storage accounting including custom modules' codes/indices."""
    custom_names = [n for n, m in model.named_modules() if isinstance(m, iv.CUSTOM_MODULE_TYPES)]
    custom_names_sorted = sorted(custom_names, key=len, reverse=True)
    custom_stats: Dict[str, Dict[str, Any]] = {}
    for name in custom_names:
        mod = get_module_by_name(model, name)
        st = mod.storage_stats()
        custom_stats[name] = st

    def is_custom_child(param_name: str) -> bool:
        return any(param_name.startswith(cn + ".") for cn in custom_names_sorted)

    generic_elems = 0
    generic_bytes = 0
    seen = set()
    dtype_elems: Dict[str, int] = {}
    for pname, p in model.named_parameters():
        if is_custom_child(pname):
            continue
        key = p.data_ptr() if p.device.type != "meta" else id(p)
        if key in seen:
            continue
        seen.add(key)
        n = p.numel()
        generic_elems += n
        generic_bytes += n * p.element_size()
        dtype_elems[str(p.dtype)] = dtype_elems.get(str(p.dtype), 0) + n

    custom_params = sum(s["stored_params"] for n, s in custom_stats.items() if not s.get("_non_owning_shared"))
    custom_bytes = sum(s["stored_bytes"] for n, s in custom_stats.items() if not s.get("_non_owning_shared"))
    int_elems = sum(s["integer_elements"] for n, s in custom_stats.items() if not s.get("_non_owning_shared"))
    int_bytes = sum(s["integer_bytes"] for n, s in custom_stats.items() if not s.get("_non_owning_shared"))
    total_params = generic_elems + custom_params
    total_bytes = generic_bytes + custom_bytes
    by_kind: Dict[str, int] = {}
    for name, m in model.named_modules():
        if isinstance(m, iv.CUSTOM_MODULE_TYPES) and not getattr(m, "_non_owning_shared", False):
            k = m.storage_stats()["kind"]
            by_kind[k] = by_kind.get(k, 0) + 1
    return {
        "stored_params": int(total_params),
        "stored_bytes": int(total_bytes),
        "generic_params": int(generic_elems),
        "generic_bytes": int(generic_bytes),
        "custom_params": int(custom_params),
        "custom_bytes": int(custom_bytes),
        "code_integer_elements": int(int_elems),
        "code_integer_bytes": int(int_bytes),
        "custom_module_counts": by_kind,
        "custom_modules": custom_stats,
        "dtype_param_elements": dtype_elems,
    }


def summarize_accounting(current: Dict[str, Any], baseline: Dict[str, Any]) -> Dict[str, Any]:
    op = max(1, baseline["stored_params"])
    ob = max(1, baseline["stored_bytes"])
    cp = current["stored_params"]
    cb = current["stored_bytes"]
    return {
        "baseline_params": baseline["stored_params"],
        "baseline_bytes": baseline["stored_bytes"],
        "current_params": cp,
        "current_bytes": cb,
        "param_ratio": cp / op,
        "byte_ratio": cb / ob,
        "param_reduction_pct": (1.0 - cp / op) * 100.0,
        "byte_reduction_pct": (1.0 - cb / ob) * 100.0,
        "bits_per_original_param": (cb * 8.0) / op,
        "bits_per_stored_item": (cb * 8.0) / max(1, cp),
        "code_integer_bytes": current["code_integer_bytes"],
        "custom_module_counts": current["custom_module_counts"],
    }


def cuda_memory_snapshot() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"available": False}
    info: Dict[str, Any] = {"available": True, "devices": []}
    for i in range(torch.cuda.device_count()):
        try:
            free, total = torch.cuda.mem_get_info(i)
            alloc = torch.cuda.memory_allocated(i)
            reserved = torch.cuda.memory_reserved(i)
            max_alloc = torch.cuda.max_memory_allocated(i)
            info["devices"].append({
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "total_bytes": int(total),
                "free_bytes": int(free),
                "allocated_bytes": int(alloc),
                "reserved_bytes": int(reserved),
                "max_allocated_bytes": int(max_alloc),
            })
        except Exception as e:
            info["devices"].append({"index": i, "error": str(e)})
    return info


def measure_decode_speed(
    model: nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int = 16,
) -> Dict[str, Any]:
    """Simple greedy decode timing (tokens/s) with exception capture."""
    if not torch.cuda.is_available():
        return {"skipped": True, "reason": "no cuda"}
    try:
        model.eval()
        dev = next(get_text_model(model).parameters()).device
        ids = input_ids.to(dev)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(
                input_ids=ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=getattr(model.config, "eos_token_id", 0) or 0,
            )
        torch.cuda.synchronize()
        dt = time.time() - t0
        gen = max(1, out.shape[1] - ids.shape[1])
        return {
            "skipped": False,
            "new_tokens": int(gen),
            "elapsed_s": dt,
            "tokens_per_s": gen / max(dt, 1e-9),
            "max_new_tokens": max_new_tokens,
        }
    except Exception as e:
        return {"skipped": True, "reason": repr(e)}


# ---------------------------------------------------------------------------
# Fidelity guardrail
# ---------------------------------------------------------------------------


def flatten_metrics(obj: Any, prefix: str = "") -> Dict[str, float]:
    out: Dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                key = f"{prefix}/{k}" if prefix else str(k)
                out[key] = float(v)
            elif isinstance(v, dict):
                sub = flatten_metrics(v, f"{prefix}/{k}" if prefix else str(k))
                out.update(sub)
    return out


def _lookup_prefix(mapping: Optional[Dict[str, float]], key: str) -> Optional[float]:
    if not mapping:
        return None
    if key in mapping:
        return float(mapping[key])
    best_len = -1
    best_val: Optional[float] = None
    for prefix, val in mapping.items():
        if key.startswith(prefix + "/") and len(prefix) > best_len:
            best_len = len(prefix)
            best_val = float(val)
    return best_val


def check_fidelity_guardrail(
    baseline_scores: Dict[str, Any],
    new_scores: Dict[str, Any],
    max_relative_drop: float = 0.05,
    lower_is_better_keys: Sequence[str] = (),
    min_abs_score_for_relative: float = 1e-6,
    max_relative_drop_by_prefix: Optional[Dict[str, float]] = None,
    max_absolute_drop_by_prefix: Optional[Dict[str, float]] = None,
    skip_missing: bool = False,
) -> Dict[str, Any]:
    """Check fidelity per metric with configurable relative/absolute tolerances.

    Default behavior is unchanged (`new >= baseline * (1 - max_relative_drop)`).
    When an absolute drop tolerance is also given for a metric, the looser (lower)
    limit of relative and absolute bounds applies: `new >= min(rel_limit, abs_limit)`.
    Prefix overrides match exact key or `prefix/...` (longest prefix wins).
    If `skip_missing` is True, baseline keys not present in `new_scores` are listed
    under `not_evaluated` instead of failing.
    """
    b = flatten_metrics(baseline_scores)
    n = flatten_metrics(new_scores)
    lower = set(lower_is_better_keys)
    per_metric = {}
    all_ok = True
    not_evaluated = []
    for key, base in b.items():
        if key not in n:
            if skip_missing:
                not_evaluated.append(key)
                continue
            per_metric[key] = {"baseline": base, "new": None, "pass": False, "reason": "missing_in_new"}
            all_ok = False
            continue
        new = n[key]
        rel_drop = _lookup_prefix(max_relative_drop_by_prefix, key)
        if rel_drop is None:
            rel_drop = max_relative_drop
        abs_drop = _lookup_prefix(max_absolute_drop_by_prefix, key)
        if key in lower:
            limit = base * (1.0 + rel_drop)
            if abs_drop is not None:
                limit = max(limit, base + abs_drop)
            ok = new <= limit
        else:
            rel_limit = base * (1.0 - rel_drop)
            limit = rel_limit
            if abs_drop is not None:
                limit = min(rel_limit, base - abs_drop)
            ok = new >= limit
        rel_change = (new - base) / max(abs(base), min_abs_score_for_relative)
        per_metric[key] = {
            "baseline": base,
            "new": new,
            "limit": limit,
            "max_relative_drop": rel_drop,
            "max_absolute_drop": abs_drop,
            "relative_change": rel_change,
            "pass": bool(ok),
        }
        if not ok:
            all_ok = False
    return {
        "pass": bool(all_ok),
        "max_relative_drop": max_relative_drop,
        "metrics": per_metric,
        "not_evaluated": sorted(not_evaluated),
    }


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def _get_layer_indices_from_cfg(cfg: Dict[str, Any]) -> Optional[List[int]]:
    li = cfg.get("layer_indices", cfg.get("layers"))
    if li is None:
        return None
    if isinstance(li, str):
        li = [int(x.strip()) for x in li.split(",") if x.strip()]
    return [int(x) for x in li]


def _match_name_filters(name: str, cfg: Dict[str, Any]) -> bool:
    pat = cfg.get("pattern", cfg.get("patterns"))
    if pat is None:
        return True
    if isinstance(pat, str):
        pats = [pat]
    else:
        pats = list(pat)
    return any(re.search(p, name) for p in pats)


def stage_prune_mlp(
    model: nn.Module,
    batches: Sequence[torch.Tensor],
    cfg: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    ratio = cfg.get("ratio", 0.1)
    ratios = cfg.get("per_layer_ratio", cfg.get("ratios"))
    layer_indices = _get_layer_indices_from_cfg(cfg)
    name_filter = cfg.get("name_filter")
    importance = iv.collect_mlp_importance(
        model, batches, name_filter=name_filter, layer_indices=layer_indices
    )
    entries = {idx: name for idx, name, _ in find_mlp_modules(model, name_filter=name_filter)}
    layer_reports = []
    total_removed = 0
    total_old = 0
    for idx in sorted(importance):
        info = importance[idx]
        inter = info["intermediate_size"]
        r = ratio
        if isinstance(ratios, dict):
            r = ratios.get(str(idx), ratios.get(idx, ratio))
        r = float(max(0.0, min(0.99, r)))
        new_inter = max(1, int(round(inter * (1.0 - r))))
        align_mult = int(cfg.get("align_multiple", 16))
        if align_mult > 1 and inter >= align_mult:
            new_inter = max(align_mult, int(round(new_inter / align_mult)) * align_mult)
            new_inter = min(inter, new_inter)
        if new_inter >= inter:
            layer_reports.append({
                "layer_idx": idx, "name": info["name"], "skipped": True,
                "reason": "ratio_zero_or_no_change", "old_intermediate": inter,
            })
            continue
        imp = info["importance"].float()
        if imp.numel() != inter:
            raise RuntimeError(f"importance size {imp.numel()} != intermediate {inter} for {info['name']}")
        keep = torch.topk(imp, k=new_inter, largest=True, sorted=False).indices.sort().values.tolist()
        removed_imp = 1.0 - float(imp[keep].sum() / (imp.sum() + 1e-12))
        mlp = get_module_by_name(model, info["name"])
        pr = iv.prune_mlp_layer(mlp, keep)
        pr.update({
            "layer_idx": idx,
            "name": info["name"],
            "ratio": 1.0 - new_inter / inter,
            "removed_importance_fraction": removed_imp,
            "calibration_tokens": info["tokens"],
        })
        layer_reports.append(pr)
        total_removed += pr["removed_params"]
        total_old += pr["old_params"]
    report = {
        "stage": "prune_mlp",
        "config": {k: v for k, v in cfg.items()},
        "layers": layer_reports,
        "pruned_layers": sum(1 for x in layer_reports if not x.get("skipped")),
        "total_old_params": total_old,
        "total_removed_params": total_removed,
        "removed_param_fraction": total_removed / max(1, total_old),
        "elapsed_s": time.time() - t0,
    }
    return report


def stage_lowrank_svd(
    model: nn.Module,
    batches: Sequence[torch.Tensor],
    cfg: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    rank = int(cfg.get("rank", cfg.get("r", 128)))
    min_dim = int(cfg.get("min_dim", 128))
    max_tokens = int(cfg.get("max_tokens", 2048))
    ridge = float(cfg.get("ridge", 1e-4))
    max_modules = cfg.get("max_modules")
    patterns = cfg.get("patterns", cfg.get("pattern"))
    if patterns is None:
        patterns = [r"self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
                    r"(linear_attn\.(in_proj_qkv|in_proj_z|out_proj))$"]
    if isinstance(patterns, str):
        patterns = [patterns]
    exclude = cfg.get("exclude_patterns")
    layer_indices = _get_layer_indices_from_cfg(cfg)
    cands = find_eligible_linears(
        model, patterns=patterns, exclude_patterns=exclude, layer_indices=layer_indices
    )
    filtered = []
    for name, lin in cands:
        if min(lin.in_features, lin.out_features) < min_dim:
            continue
        filtered.append((name, lin))
    if max_modules is not None:
        filtered.sort(key=lambda nl: nl[1].weight.numel(), reverse=True)
        keep = filtered[: int(max_modules)]
        filtered = sorted(keep, key=lambda nl: nl[0])
    names = [n for n, _ in filtered]
    if not names:
        return {"stage": "lowrank_svd", "config": cfg, "modules": [], "skipped": "no_eligible_modules", "elapsed_s": time.time() - t0}
    if context is not None and context.get("only_names") is not None:
        allowed = set(context["only_names"])
        names = [n for n in names if n in allowed]
    act_samples = iv.collect_module_inputs(
        model, batches, names, max_tokens_per_module=max_tokens,
        storage_dtype=torch.float16 if max_tokens > 2048 else torch.float32,
    )
    compute_dev = torch.device("cuda:0") if (torch.cuda.is_available() and cfg.get("device", "auto") != "cpu") else torch.device("cpu")
    module_reports = []
    for name in names:
        lin = get_module_by_name(model, name)
        if not isinstance(lin, nn.Linear):
            continue
        old_params = lin.weight.numel() + (lin.bias.numel() if lin.bias is not None else 0)
        old_bytes = lin.weight.numel() * lin.weight.element_size() + (
            lin.bias.numel() * lin.bias.element_size() if lin.bias is not None else 0
        )
        r_eff = rank
        new_params = r_eff * (lin.in_features + lin.out_features) + (
            lin.bias.numel() if lin.bias is not None else 0
        )
        if bool(cfg.get("skip_unprofitable", True)) and new_params >= old_params:
            module_reports.append({
                "name": name, "skipped": True, "reason": "rank_not_smaller",
                "in_features": lin.in_features, "out_features": lin.out_features,
                "rank": rank, "old_params": old_params,
            })
            continue
        X = act_samples.get(name)
        if X is None or X.shape[0] == 0:
            module_reports.append({"name": name, "skipped": True, "reason": "no_activations"})
            continue
        try:
            try:
                info = iv.factorize_linear_activation_weighted(
                    lin, X, r_eff, ridge=ridge, compute_device=compute_dev
                )
            except RuntimeError as e:
                if compute_dev.type == "cuda":
                    info = iv.factorize_linear_activation_weighted(
                        lin, X, r_eff, ridge=ridge, compute_device=torch.device("cpu")
                    )
                else:
                    raise e
            new_mod = iv.replace_linear_with_factorized(lin, info)
            set_module_by_name(model, name, new_mod)
            module_reports.append({
                "name": name,
                "skipped": False,
                "in_features": info["in_features"],
                "out_features": info["out_features"],
                "rank": info["rank"],
                "old_params": info["old_params"],
                "new_params": info["new_params"],
                "old_bytes": old_bytes,
                "new_bytes": info["new_params"] * lin.weight.element_size(),
                "rel_frob_error_fp32": info["rel_frob_error_fp32"],
                "rel_frob_error_cast": info["rel_frob_error_cast"],
                "rel_output_error_weighted": info["rel_output_error_weighted"],
                "energy_captured": info["energy_captured"],
                "activation_samples": int(X.shape[0]),
            })
        except Exception as e:
            module_reports.append({"name": name, "skipped": True, "reason": repr(e)})
    done = [m for m in module_reports if not m.get("skipped")]
    report = {
        "stage": "lowrank_svd",
        "config": {k: v for k, v in cfg.items()},
        "modules": module_reports,
        "factorized_modules": len(done),
        "old_params": sum(m["old_params"] for m in done),
        "new_params": sum(m["new_params"] for m in done),
        "mean_rel_frob_error_cast": (sum(m["rel_frob_error_cast"] for m in done) / len(done)) if done else None,
        "mean_rel_output_error_weighted": (sum(m["rel_output_error_weighted"] for m in done) / len(done)) if done else None,
        "elapsed_s": time.time() - t0,
    }
    return report


def stage_sparsify(
    model: nn.Module,
    batches: Sequence[torch.Tensor],
    cfg: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    sparsity = float(cfg.get("sparsity", 0.8))
    sparsity_by_layer = cfg.get("per_layer_sparsity")
    per_row = bool(cfg.get("per_row", False))
    mode = str(cfg.get("mode", "compact"))
    min_dim = int(cfg.get("min_dim", 128))
    max_modules = cfg.get("max_modules")
    patterns = cfg.get("patterns", cfg.get("pattern"))
    patterns = patterns if patterns is not None else [r"mlp\.(gate_proj|up_proj|down_proj)$"]
    if isinstance(patterns, str):
        patterns = [patterns]
    exclude = cfg.get("exclude_patterns")
    layer_indices = _get_layer_indices_from_cfg(cfg)
    cands = find_eligible_linears(model, patterns=patterns, exclude_patterns=exclude, layer_indices=layer_indices)
    filtered = [(n, m) for n, m in cands if min(m.in_features, m.out_features) >= min_dim]
    if max_modules is not None:
        filtered.sort(key=lambda nl: nl[1].weight.numel(), reverse=True)
        filtered = sorted(filtered[: int(max_modules)], key=lambda nl: nl[0])
    module_reports = []
    for name, lin in filtered:
        s = sparsity
        if isinstance(sparsity_by_layer, dict):
            m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
            if m:
                s = float(sparsity_by_layer.get(m.group(1), sparsity_by_layer.get(int(m.group(1)), sparsity)))
        try:
            info = iv.sparsify_linear(lin, s, per_row=per_row, mode=mode)
        except Exception as e:
            module_reports.append({"name": name, "skipped": True, "reason": repr(e)})
            continue
        new_mod = info.pop("module")
        if mode == "compact":
            new_mod.train(lin.training)
            set_module_by_name(model, name, new_mod)
        info.update({"name": name, "skipped": False})
        module_reports.append(info)
    done = [m for m in module_reports if not m.get("skipped")]
    old_b = sum(m["old_bytes"] for m in done)
    new_b = sum(m["new_bytes"] for m in done)
    return {
        "stage": "sparsify",
        "config": {k: v for k, v in cfg.items()},
        "modules": module_reports,
        "sparsified_modules": len(done),
        "total_old_params": sum(m["old_params"] for m in done),
        "total_new_stored_params": sum(m["new_params"] for m in done),
        "total_old_bytes": old_b,
        "total_new_bytes": new_b,
        "byte_ratio_this_stage": new_b / max(1, old_b),
        "mean_rel_frob_error": (sum(m["rel_frob_error"] for m in done) / len(done)) if done else None,
        "mode": mode,
        "honesty_note": (
            "compact mode stores values+int32 indices and counts index bytes; "
            "dense mode zeros weights in place and does NOT reduce stored bytes."
        ),
        "elapsed_s": time.time() - t0,
    }


def stage_vq(
    model: nn.Module,
    batches: Sequence[torch.Tensor],
    cfg: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    requested_g = int(cfg.get("group_size", cfg.get("G", 16)))
    k = int(cfg.get("K", cfg.get("num_templates", cfg.get("rank", 256))))
    iters = int(cfg.get("iters", 12))
    min_dim = int(cfg.get("min_dim", 256))
    max_matrices = cfg.get("max_matrices")
    patterns = cfg.get("patterns", cfg.get("pattern"))
    if patterns is None:
        patterns = [r"self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
                    r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$"]
    if isinstance(patterns, str):
        patterns = [patterns]
    exclude = cfg.get("exclude_patterns")
    layer_indices = _get_layer_indices_from_cfg(cfg)
    cands = find_eligible_linears(model, patterns=patterns, exclude_patterns=exclude, layer_indices=layer_indices)
    filtered = [(n, m) for n, m in cands if min(m.in_features, m.out_features) >= min_dim]
    filtered.sort(key=lambda nl: nl[1].weight.numel(), reverse=True)
    if max_matrices is not None:
        filtered = filtered[: int(max_matrices)]
    if cfg.get("sort_by_name", True):
        filtered = sorted(filtered, key=lambda nl: nl[0])
    compute_dev = torch.device("cuda:0") if (torch.cuda.is_available() and cfg.get("device", "auto") != "cpu") else torch.device("cpu")
    module_reports = []
    for name, lin in filtered:
        if not isinstance(lin, nn.Linear):
            continue
        in_f, out_f = lin.in_features, lin.out_features
        g = iv.choose_group_size(in_f, preferred=(requested_g, 8, 4, 2))
        if (g != requested_g) and not bool(cfg.get("allow_fallback_group_size", True)):
            module_reports.append({"name": name, "skipped": True, "reason": f"group_size_{requested_g}_not_divisor"})
            continue
        if g < 4:
            module_reports.append({"name": name, "skipped": True, "reason": f"fallback_group_too_small_{g}", "in_features": in_f})
            continue
        old_params = lin.weight.numel() + (lin.bias.numel() if lin.bias is not None else 0)
        old_bytes = lin.weight.numel() * lin.weight.element_size() + (
            lin.bias.numel() * lin.bias.element_size() if lin.bias is not None else 0
        )
        n_groups = (in_f * out_f) // g
        new_bytes_est = k * g * lin.weight.element_size() + 2 * n_groups + 8 * n_groups
        if bool(cfg.get("skip_unprofitable", True)) and new_bytes_est >= old_bytes:
            module_reports.append({
                "name": name, "skipped": True, "reason": "vq_not_smaller_bytes",
                "in_features": in_f, "out_features": out_f, "group_size": g,
                "old_bytes": old_bytes, "new_bytes_est": new_bytes_est,
            })
            continue
        try:
            W = lin.weight.detach()
            try:
                enc = iv.vq_encode_weights(
                    W, k=k, group_size=g, iters=iters,
                    seed=int(cfg.get("seed", 0)),
                    device=compute_dev,
                )
            except RuntimeError as e:
                if compute_dev.type == "cuda":
                    enc = iv.vq_encode_weights(
                        W, k=k, group_size=g, iters=iters,
                        seed=int(cfg.get("seed", 0)),
                        device=torch.device("cpu"),
                    )
                else:
                    raise e
            codebook = enc["codebook"]
            ids = enc["template_ids"]
            sym = enc["sym_codes"]
            W_hat = iv.vq_decode_weights(
                codebook.to(compute_dev), ids.to(compute_dev), sym.to(compute_dev),
                (out_f, in_f), g, perm_bits=enc["perm_bits"],
                out_dtype=lin.weight.dtype,
            )
            W_cpu = W.detach().float().cpu()
            W_hat_cpu = W_hat.float().cpu()
            rel_err = float(
                (W_hat_cpu - W_cpu).pow(2).sum().sqrt()
                / (W_cpu.pow(2).sum().sqrt() + 1e-12)
            )
            mod = iv.VQLinear(
                in_f, out_f, g, enc["rank"],
                bias=lin.bias is not None,
                dtype=lin.weight.dtype,
                device=lin.weight.device,
                codebook=codebook.to(device=lin.weight.device, dtype=lin.weight.dtype),
                perm_bits=enc["perm_bits"],
                id_dtype=ids.dtype,
            )
            with torch.no_grad():
                mod.template_ids.copy_(ids.to(device=lin.weight.device))
                mod.sym_codes.copy_(sym.to(device=lin.weight.device))
                if lin.bias is not None:
                    mod.bias.copy_(lin.bias.detach())
            st = mod.storage_stats()
            if bool(cfg.get("skip_unprofitable", True)) and st["stored_bytes"] >= old_bytes:
                module_reports.append({
                    "name": name, "skipped": True, "reason": "vq_not_smaller_bytes_actual",
                    "old_bytes": old_bytes, "new_bytes": st["stored_bytes"],
                })
                continue
            mod.train(lin.training)
            set_module_by_name(model, name, mod)
            module_reports.append({
                "name": name,
                "skipped": False,
                "in_features": in_f,
                "out_features": out_f,
                "group_size": g,
                "requested_group_size": requested_g,
                "num_templates": enc["rank"],
                "n_groups": enc["n_groups"],
                "old_params": int(old_params),
                "new_stored_params": int(st["stored_params"]),
                "old_bytes": int(old_bytes),
                "new_bytes": int(st["stored_bytes"]),
                "integer_bytes": int(st["integer_bytes"]),
                "rel_frob_error": rel_err,
                "perm_bits": enc["perm_bits"],
            })
        except Exception as e:
            module_reports.append({"name": name, "skipped": True, "reason": repr(e)})
    done = [m for m in module_reports if not m.get("skipped")]
    old_b = sum(m["old_bytes"] for m in done)
    new_b = sum(m["new_bytes"] for m in done)
    return {
        "stage": "vq_permutation",
        "config": {k: v for k, v in cfg.items()},
        "modules": module_reports,
        "vq_modules": len(done),
        "total_old_bytes": old_b,
        "total_new_bytes": new_b,
        "total_old_params": sum(m["old_params"] for m in done),
        "total_new_stored_params": sum(m["new_stored_params"] for m in done),
        "byte_ratio_this_stage": new_b / max(1, old_b),
        "mean_rel_frob_error": (sum(m["rel_frob_error"] for m in done) / len(done)) if done else None,
        "accounting_note": (
            "Each group of G weights is stored as one template id (uint16) and one packed "
            "symmetry code (uint64: Lehmer permutation rank + G sign bits), 10 bytes/group. "
            "Both integers per group are counted as stored params; bytes are exact."
        ),
        "elapsed_s": time.time() - t0,
    }


def stage_quant_int8(
    model: nn.Module,
    batches: Sequence[torch.Tensor],
    cfg: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    patterns = cfg.get("patterns", cfg.get("pattern"))
    if patterns is None:
        patterns = [r"self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
                    r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$"]
    if isinstance(patterns, str):
        patterns = [patterns]
    min_dim = int(cfg.get("min_dim", 256))
    max_modules = cfg.get("max_modules")
    group_size = int(cfg.get("group_size", 0) or 0)
    mse_search = bool(cfg.get("mse_search", False))
    layer_indices = _get_layer_indices_from_cfg(cfg)
    cands = find_eligible_linears(
        model, patterns=patterns, exclude_patterns=cfg.get("exclude_patterns"),
        layer_indices=layer_indices,
    )
    filtered = [(n, m) for n, m in cands if min(m.in_features, m.out_features) >= min_dim]
    if max_modules is not None:
        filtered.sort(key=lambda nl: nl[1].weight.numel(), reverse=True)
        filtered = sorted(filtered[: int(max_modules)], key=lambda nl: nl[0])
    reports = []
    for name, lin in filtered:
        try:
            if group_size and group_size > 0:
                if lin.in_features % group_size != 0:
                    reports.append({"name": name, "skipped": True,
                                    "reason": f"group_size_{group_size}_not_divisor"})
                    continue
                info = iv.quantize_linear_int8_group(lin, group_size=group_size, mse_search=mse_search)
            else:
                info = iv.quantize_linear_int8(lin)
            mod = info.pop("module")
            info.pop("stats", None)
            mod.train(lin.training)
            set_module_by_name(model, name, mod)
            info.update({"name": name, "skipped": False})
            reports.append(info)
        except Exception as e:
            reports.append({"name": name, "skipped": True, "reason": repr(e)})
    done = [m for m in reports if not m.get("skipped")]
    old_b = sum(m["old_bytes"] for m in done)
    new_b = sum(m["new_bytes"] for m in done)
    return {
        "stage": "quant_int8_group" if group_size else "quant_int8_reference",
        "config": {k: v for k, v in cfg.items()},
        "modules": reports,
        "quantized_modules": len(done),
        "total_old_bytes": old_b,
        "total_new_bytes": new_b,
        "byte_ratio_this_stage": new_b / max(1, old_b),
        "mean_rel_frob_error": (sum(m["rel_frob_error"] for m in done) / len(done)) if done else None,
        "honesty_note": ("Quantization reference: symmetric int8 with fp16 scales "
                         + (f"(group_size={group_size}, mse_search={mse_search}); " if group_size else "(per-row); ")
                         + "scales counted as stored params and bytes."),
        "elapsed_s": time.time() - t0,
    }


def stage_distill(
    model: nn.Module,
    batches: Sequence[torch.Tensor],
    cfg: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    teacher_targets = {} if context is None else context.get("teacher_targets", {})
    target_layers = _get_layer_indices_from_cfg(cfg)
    if target_layers is None:
        target_layers = sorted(int(k) for k in teacher_targets.keys())
    steps = int(cfg.get("steps", 10))
    max_batches = cfg.get("max_batches")
    use_batches = list(batches)
    if max_batches is not None:
        use_batches = use_batches[: int(max_batches)]
        teacher_targets = {
            k: list(v)[: int(max_batches)] for k, v in teacher_targets.items()
        }
    info = iv.distill_recover(
        model,
        use_batches,
        teacher_targets,
        target_layers,
        steps=steps,
        lr=float(cfg.get("lr", 1e-4)),
        trainable=cfg.get("trainable", "custom"),
        time_limit_s=cfg.get("time_limit_s"),
        grad_clip=float(cfg.get("grad_clip", 1.0)),
        seed=int(cfg.get("seed", 0)),
    )
    info.update({"stage": "distill_recover", "config": cfg, "elapsed_s": time.time() - t0})
    if "skipped" in info:
        info["skipped"] = True
    return info



_TEXT_LINEAR_PATTERNS = [
    r"self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
    r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$",
    r"mlp\.(gate_proj|up_proj|down_proj)$",
]


def _as_list(x):
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    return list(x)


def _parse_int_set(v) -> Optional[set]:
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("all", "*", "true"):
            return "all"  # type: ignore[return-value]
        return {int(x.strip()) for x in s.split(",") if x.strip()}
    return {int(x) for x in v}


def _layer_idx_of(name: str) -> Optional[int]:
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


@torch.no_grad()
def stage_lattice(
    model: nn.Module,
    batches: Sequence[torch.Tensor],
    cfg: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Lattice-code target linears (Step 9: Z^16, ||z||^2<=280, row fp16 scale; optional Step 11 residual code).

    Uses group-joint lattice GPTQ when calibration Hessians are available and large enough,
    otherwise RTN row-scale encoding. Supports mixed 1-code / 2-code policies via
    residual_patterns / one_code_patterns and residual_layers / one_code_layers.
    """
    from .gptq import collect_hessians, make_lattice_embedding_module, make_lattice_module_from_linear, sequential_layer_gptq

    t0 = time.time()
    patterns = cfg.get("patterns")
    if patterns is None:
        patterns = list(_TEXT_LINEAR_PATTERNS)
        if cfg.get("include_visual", False):
            patterns += [r"attn\.(qkv|proj)$", r"(mlp|merger)\.linear_fc[12]$"]
    patterns = _as_list(patterns)
    target_modules = cfg.get("target_modules")
    if target_modules is not None:
        target_set = set(_as_list(target_modules))
    else:
        target_set = None

    include_visual = bool(cfg.get("include_visual", False))
    ex = [r"embed_tokens", r"lm_head"]
    if not include_visual:
        ex += [r"visual", r"vision"]
    ex += _as_list(cfg.get("exclude_patterns"))

    min_dim = int(cfg.get("min_dim", 256))
    method = str(cfg.get("method", "gptq"))
    base_residual = bool(cfg.get("residual", False))
    scale2_div = float(cfg.get("scale2_div", 8.0))
    target_norm2 = float(cfg.get("target_norm2", 210.0))
    damp_pct = float(cfg.get("damp_pct", 0.05))
    max_calib_tokens = int(cfg.get("max_calib_tokens", 98304))
    micro_batch_tokens = int(cfg.get("micro_batch_tokens", 16384))
    sequential = bool(cfg.get("sequential", False))
    refit_scale_h = bool(cfg.get("refit_scale_h", False))

    res_pats = [re.compile(p) for p in _as_list(cfg.get("residual_patterns"))]
    one_pats = [re.compile(p) for p in _as_list(cfg.get("one_code_patterns"))]
    res_layers = _parse_int_set(cfg.get("residual_layers"))
    one_layers = _parse_int_set(cfg.get("one_code_layers"))
    res_modules = set(_as_list(cfg.get("residual_modules")))
    one_modules = set(_as_list(cfg.get("one_code_modules")))
    visual_residual = bool(cfg.get("visual_residual", True))

    def decide_residual(name: str, default_val: bool) -> bool:
        r = bool(default_val)
        li = _layer_idx_of(name)
        if any(p.search(name) for p in res_pats):
            r = True
        if res_layers is not None and (res_layers == "all" or (li is not None and li in res_layers)):
            r = True
        if name in res_modules:
            r = True
        if any(p.search(name) for p in one_pats):
            r = False
        if one_layers is not None and (one_layers == "all" or (li is not None and li in one_layers)):
            r = False
        if name in one_modules:
            r = False
        return r

    layer_indices = _get_layer_indices_from_cfg(cfg)
    cands = find_eligible_linears(
        model, patterns=patterns, exclude_patterns=ex, layer_indices=layer_indices,
    )
    if target_set is not None:
        cands = [(n, m) for n, m in cands if n in target_set]
    filtered = []
    skipped_small = []
    for n, m in cands:
        if min(int(m.in_features), int(m.out_features)) < min_dim or int(m.in_features) % 16 != 0:
            skipped_small.append(n)
            continue
        filtered.append((n, m))
    filtered.sort(key=lambda x: x[0])

    include_lm_head = bool(cfg.get("include_lm_head", False))
    include_embed_tokens = bool(cfg.get("include_embed_tokens", False))
    share_embed_lm_head = bool(cfg.get("share_embed_lm_head", True))
    lm_head_method = str(cfg.get("lm_head_method", method))
    lm_head_residual_cfg = cfg.get("lm_head_residual", None)
    embed_residual_cfg = cfg.get("embed_residual", None)
    embed_target_norm2 = float(cfg.get("embed_target_norm2", target_norm2))

    emb_mod = model.get_input_embeddings() if include_embed_tokens else None
    emb_name = None
    lm_mod = model.get_output_embeddings() if include_lm_head else None
    lm_name = None
    is_tied = False
    if emb_mod is not None:
        for n, m in model.named_modules():
            if m is emb_mod:
                emb_name = n
                break
    if include_lm_head or include_embed_tokens:
        for n, m in model.named_modules():
            if n == "lm_head" or (lm_name is None and isinstance(m, nn.Linear) and emb_mod is not None
                                   and m.out_features == emb_mod.weight.shape[0] and m.in_features == emb_mod.weight.shape[1]
                                   and not n.startswith("model.")):
                lm_name = n
                lm_mod = m
                break
    if include_lm_head and lm_mod is None:
        raise ValueError("lm_head not found for include_lm_head=True")
    if emb_mod is not None and lm_mod is not None:
        is_tied = bool(
            getattr(model.config, "tie_word_embeddings", False)
            or (hasattr(lm_mod, "weight") and hasattr(emb_mod, "weight")
                and lm_mod.weight is emb_mod.weight)
            or (hasattr(lm_mod, "weight") and lm_mod.weight.data_ptr() == emb_mod.weight.data_ptr()
                and lm_mod.weight.numel() > 0)
        )
    share_lm = bool(include_lm_head and include_embed_tokens and share_embed_lm_head and is_tied and lm_name != emb_name)

    # Encode helper shared by sequential and parallel-Hessian paths
    reports = []
    def encode_and_set_linear(name: str, lin: nn.Linear, H_use: Optional[torch.Tensor]):
        used_method = "gptq" if H_use is not None else "rtn"
        r = decide_residual(name, base_residual if "visual" not in name else visual_residual)
        mod, info = make_lattice_module_from_linear(
            lin, H_use, residual=r, target_norm2=target_norm2, scale2_div=scale2_div,
            damp_pct=damp_pct, method=used_method, refit_scale_h=refit_scale_h,
        )
        mod.train(lin.training)
        set_module_by_name(model, name, mod)
        reports.append({
            "name": name, "skipped": False, "method_used": used_method,
            "residual": bool(mod.residual),
            "rel_frob_error": info["rel_frob_error"],
            "old_numel": int(lin.in_features * lin.out_features),
            "stored_bytes": int(mod.storage_stats()["stored_bytes"]),
        })

    if sequential and method == "gptq" and len(batches) > 0 and filtered:
        fmap = dict(filtered)
        def seq_cb(name: str, H_cpu_l: Optional[torch.Tensor], tok_c: int):
            encode_and_set_linear(name, fmap[name], H_cpu_l if method == "gptq" else None)
        seq_info = sequential_layer_gptq(
            model, batches, [n for n, _ in filtered], seq_cb,
            max_calib_tokens=max_calib_tokens, micro_batch_tokens=micro_batch_tokens,
        )
        print(f"[stage_lattice] sequential GPTQ finished in {seq_info['sequential_elapsed_s']:.1f}s", flush=True)
        # Reports for sequential path built in order of callback completion; sort by name below
        reports.sort(key=lambda r: r["name"])
    else:
        h_names = [n for n, _ in filtered if method == "gptq"]
        h_cpu: Dict[str, torch.Tensor] = {}
        tok_counts: Dict[str, int] = {}
        if method == "gptq" and h_names and len(batches) > 0:
            th = time.time()
            h_cpu, tok_counts = collect_hessians(
                model, batches, h_names, max_tokens=max_calib_tokens, micro_batch_tokens=micro_batch_tokens,
            )
            print(f"[stage_lattice] collected Hessians for {len(h_names)} modules in {time.time()-th:.1f}s", flush=True)
        for name, lin in filtered:
            tok_c = tok_counts.get(name, 0)
            H_use = None
            if method == "gptq" and name in h_cpu and tok_c >= max(1024, lin.in_features // 2):
                H_use = h_cpu[name]
            encode_and_set_linear(name, lin, H_use)
        del h_cpu

    # Embedding + lm_head (only after linear GPTQ is done so original weights were used)
    embed_done = False
    if include_embed_tokens and emb_mod is not None and isinstance(emb_mod, nn.Embedding):
        eres = bool(embed_residual_cfg) if embed_residual_cfg is not None else base_residual
        le, info_e = make_lattice_embedding_module(
            emb_mod, residual=eres, target_norm2=embed_target_norm2, scale2_div=scale2_div,
        )
        set_module_by_name(model, emb_name, le)
        reports.append({
            "name": emb_name, "skipped": False, "method_used": "rtn_embed",
            "residual": eres, "rel_frob_error": info_e.get("rel_frob_error"),
            "stored_bytes": int(le.storage_stats()["stored_bytes"]),
        })
        embed_done = True

    if include_lm_head and lm_mod is not None and isinstance(lm_mod, nn.Linear):
        if share_lm:
            emb_lattice_mod = model.get_submodule(emb_name)
            lml = iv.LatticeLinear(
                int(emb_lattice_mod.in_features), int(emb_lattice_mod.out_features),
                group_size=16, residual=emb_lattice_mod.residual, scale2_div=emb_lattice_mod.scale2_div,
                bias=lm_mod.bias is not None, weight_dtype=emb_lattice_mod.weight_dtype, device=emb_lattice_mod.codes.device,
            )
            if lm_mod.bias is not None:
                lml.bias.data.copy_(lm_mod.bias.detach().to(device=lml.codes.device, dtype=emb_lattice_mod.weight_dtype))
            lml.share_storage_from(emb_lattice_mod, source_name=emb_name)
            set_module_by_name(model, lm_name, lml)
            reports.append({
                "name": lm_name, "skipped": False, "method_used": "shared_from_embed",
                "residual": lml.residual, "shared_from": emb_name,
                "stored_bytes": 0,  # non-owning shared
            })
        else:
            lres = bool(lm_head_residual_cfg) if lm_head_residual_cfg is not None else base_residual
            H_lm_use = None
            if lm_head_method == "gptq" and len(batches) > 0:
                h_lm, t_lm = collect_hessians(model, batches, [lm_name], max_tokens=32768, micro_batch_tokens=micro_batch_tokens)
                if t_lm.get(lm_name, 0) >= max(1024, lm_mod.in_features // 2):
                    H_lm_use = h_lm.get(lm_name)
            use_h = H_lm_use is not None
            lmod, info_l = make_lattice_module_from_linear(
                lm_mod, H_lm_use, residual=lres,
                target_norm2=target_norm2, scale2_div=scale2_div, damp_pct=damp_pct,
                method="gptq" if use_h else "rtn", refit_scale_h=refit_scale_h,
            )
            set_module_by_name(model, lm_name, lmod)
            reports.append({
                "name": lm_name, "skipped": False,
                "method_used": "gptq" if use_h else "rtn", "residual": lres,
                "rel_frob_error": info_l["rel_frob_error"],
                "stored_bytes": int(lmod.storage_stats()["stored_bytes"]),
            })

    done = [m for m in reports if not m.get("skipped")]
    for mod in model.modules():
        if hasattr(mod, "invalidate_cache"):
            mod.invalidate_cache()
    torch.cuda.empty_cache()
    n_gptq = sum(1 for m in done if m["method_used"] == "gptq")
    n_rtn = sum(1 for m in done if m["method_used"].startswith("rtn"))
    old_b = sum(int(2 * m["old_numel"]) for m in done if "old_numel" in m)
    new_b = sum(m["stored_bytes"] for m in done)
    return {
        "stage": "lattice",
        "config": {k: v for k, v in cfg.items()},
        "modules": reports,
        "lattice_modules": len(done),
        "gptq_modules": n_gptq,
        "rtn_modules": n_rtn,
        "skipped_small_count": len(skipped_small),
        "mean_rel_frob_error": (
            sum(m["rel_frob_error"] for m in done if m.get("rel_frob_error") is not None)
            / max(1, sum(1 for m in done if m.get("rel_frob_error") is not None))
        ),
        "total_old_linear_bytes": old_b,
        "total_new_bytes": new_b,
        "honesty_note": (
            "Lattice Z^16 ||z||^2<=280 codes: one int64 code integer per 16 weights per code vector "
            "(1 code = 4.0 bits/weight + row fp16 scale; 2-code residual s1/scale2_div = ~8 bits/weight). "
            "Stored params count integer codes + scales (non-owning tied lm_head excluded). "
            "Runtime dense weight cache is not counted in stored_bytes."
        ),
        "elapsed_s": time.time() - t0,
    }


@torch.no_grad()
def stage_quant_gptq(
    model: nn.Module,
    batches: Sequence[torch.Tensor],
    cfg: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Packed symmetric int4 group quantization with GPTQ compensation (comparison/fallback)."""
    from .gptq import collect_hessians, make_int4_group_module

    t0 = time.time()
    patterns = _as_list(cfg.get("patterns")) or [
        r"self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
        r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$",
        r"mlp\.(gate_proj|up_proj|down_proj)$",
    ]
    ex = [r"embed_tokens", r"lm_head"] + _as_list(cfg.get("exclude_patterns"))
    min_dim = int(cfg.get("min_dim", 256))
    group_size = int(cfg.get("group_size", 128))
    damp_pct = float(cfg.get("damp_pct", 0.01))
    method = str(cfg.get("method", "gptq"))
    mse_clip = bool(cfg.get("mse_clip", True))
    max_calib_tokens = int(cfg.get("max_calib_tokens", 98304))
    micro_batch_tokens = int(cfg.get("micro_batch_tokens", 16384))

    layer_indices = _get_layer_indices_from_cfg(cfg)
    cands = find_eligible_linears(model, patterns=patterns, exclude_patterns=ex, layer_indices=layer_indices)
    filtered = sorted(
        [(n, m) for n, m in cands
         if min(int(m.in_features), int(m.out_features)) >= min_dim and int(m.in_features) % group_size == 0],
        key=lambda x: x[0],
    )
    names = [n for n, _ in filtered]
    h_cpu, tok_counts = {}, {}
    if method == "gptq" and names and len(batches) > 0:
        h_cpu, tok_counts = collect_hessians(
            model, batches, names, max_tokens=max_calib_tokens, micro_batch_tokens=micro_batch_tokens,
        )
    reports = []
    for name, lin in filtered:
        use_h = method == "gptq" and name in h_cpu and tok_counts.get(name, 0) >= max(1024, lin.in_features // 2)
        qm, info = make_int4_group_module(
            lin, h_cpu.get(name) if use_h else None, group_size=group_size,
            damp_pct=damp_pct, mse_clip=mse_clip,
        )
        qm.train(lin.training)
        set_module_by_name(model, name, qm)
        stt = qm.storage_stats()
        reports.append({
            "name": name, "method_used": "gptq" if use_h else "rtn",
            "rel_frob_error": info["rel_frob_error"], "stored_bytes": int(stt["stored_bytes"]),
            "old_bytes": int(lin.weight.numel() * lin.weight.element_size()),
        })
    old_b = sum(r["old_bytes"] for r in reports)
    new_b = sum(r["stored_bytes"] for r in reports)
    return {
        "stage": "quant_gptq_int4",
        "config": dict(cfg),
        "modules": reports,
        "quantized_modules": len(reports),
        "mean_rel_frob_error": (sum(r["rel_frob_error"] for r in reports) / len(reports)) if reports else None,
        "total_old_bytes": old_b,
        "total_new_bytes": new_b,
        "elapsed_s": time.time() - t0,
    }



def stage_recover(
    model: nn.Module,
    batches: Sequence[torch.Tensor],
    cfg: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Post-compression recovery of lattice row scales (+ optional norms) against teacher outputs/hidden states."""
    t0 = time.time()
    teacher = (context or {}).get("recovery_teacher")
    if teacher is None:
        raise ValueError("stage_recover requires context['recovery_teacher'] (precomputed before compression)")
    info = iv.recover_lattice_scales(
        model,
        batches,
        teacher,
        steps=int(cfg.get("steps", 200)),
        micro_batch_size=int(cfg.get("micro_batch_size", 4)),
        lr_scales=float(cfg.get("lr_scales", 1e-3)),
        lr_norms=float(cfg.get("lr_norms", 5e-4)),
        train_norms=bool(cfg.get("train_norms", True)),
        w_kl=float(cfg.get("w_kl", 1.0)),
        w_ce=float(cfg.get("w_ce", 1.0)),
        w_hid=float(cfg.get("w_hid", 1.0)),
        temp=float(cfg.get("temp", 1.0)),
        wrong_weight=float(cfg.get("wrong_weight", 3.0)),
        grad_clip=float(cfg.get("grad_clip", 1.0)),
        logit_chunk_tokens=int(cfg.get("logit_chunk_tokens", 128)),
        warmup_steps=int(cfg.get("warmup_steps", 10)),
        time_limit_s=cfg.get("time_limit_s"),
        seed=int(cfg.get("seed", 0)),
    )
    info.update({"stage": "recover", "config": cfg, "elapsed_s": time.time() - t0})
    return info


STAGE_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "recover": stage_recover,
    "recover_scales": stage_recover,
    "distill_scales": stage_recover,
    "prune_mlp": stage_prune_mlp,
    "ffn_pruning": stage_prune_mlp,
    "lowrank_svd": stage_lowrank_svd,
    "svd": stage_lowrank_svd,
    "sparsify": stage_sparsify,
    "vq": stage_vq,
    "vq_permutation": stage_vq,
    "quant_int8": stage_quant_int8,
    "lattice": stage_lattice,
    "quant_lattice": stage_lattice,
    "quant_gptq": stage_quant_gptq,
    "quant_gptq_int4": stage_quant_gptq,
    "distill": stage_distill,
    "distill_recover": stage_distill,
}


def run_stage(
    model: nn.Module,
    batches: Sequence[torch.Tensor],
    stage_name: str,
    cfg: Optional[Dict[str, Any]] = None,
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    key = stage_name
    if key not in STAGE_REGISTRY:
        raise KeyError(f"unknown stage '{stage_name}'; available: {sorted(STAGE_REGISTRY)}")
    fn = STAGE_REGISTRY[key]
    cfg = cfg or {}
    if context is None:
        context = {}
    # Fill in default calibration batches if stage needs them and caller passed None.
    if batches is None:
        batches = context.get("calibration_batches", [])
    return fn(model, batches, cfg, context=context)
