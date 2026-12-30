"""Shared helpers for inspecting and editing HuggingFace Qwen-family models.

Everything is discovered from the loaded model (module names / attributes), not
hard-coded to a particular checkpoint size.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn


_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)$")


def get_module_by_name(root: nn.Module, name: str) -> nn.Module:
    mod: Any = root
    for part in name.split("."):
        if part.isdigit():
            mod = mod[int(part)]
        else:
            mod = getattr(mod, part)
    return mod


def get_parent_and_attr(root: nn.Module, name: str) -> Tuple[nn.Module, str]:
    parts = name.split(".")
    parent: Any = root
    for part in parts[:-1]:
        if part.isdigit():
            parent = parent[int(part)]
        else:
            parent = getattr(parent, part)
    return parent, parts[-1]


def set_module_by_name(root: nn.Module, name: str, new_module: nn.Module) -> None:
    parent, attr = get_parent_and_attr(root, name)
    if attr.isdigit():
        parent[int(attr)] = new_module
    else:
        setattr(parent, attr, new_module)


def get_text_model(model: nn.Module) -> nn.Module:
    """Return the language-model backbone of a Qwen3.5 wrapper (or the model itself)."""
    # Qwen3_5ForConditionalGeneration: .model.language_model
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "language_model"):
        return inner.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    if hasattr(model, "layers") and hasattr(model, "embed_tokens"):
        return model
    raise ValueError("Could not locate text model (expected .model.language_model, .language_model or .layers)")


def find_named_modules_matching(
    model: nn.Module,
    predicate,
    name_filter: Optional[str] = None,
) -> List[Tuple[str, nn.Module]]:
    out = []
    rx = re.compile(name_filter) if name_filter else None
    for name, mod in model.named_modules():
        if not name:
            continue
        if rx is not None and not rx.search(name):
            continue
        try:
            if predicate(name, mod):
                out.append((name, mod))
        except Exception:
            pass
    return out


def find_decoder_layers(model: nn.Module) -> List[Tuple[int, str, nn.Module]]:
    """Find decoder layers by class/attribute structure, returning (layer_idx, name, module)."""
    result = []
    for name, mod in model.named_modules():
        m = _LAYER_RE.search(name)
        if not m:
            continue
        if hasattr(mod, "mlp") and (hasattr(mod, "self_attn") or hasattr(mod, "linear_attn")):
            result.append((int(m.group(1)), name, mod))
    result.sort(key=lambda x: (x[0], x[1]))
    # If a model has two stacks with same layer idx (unlikely for language stack),
    # keep the language_model path preferentially.
    by_idx: Dict[int, Tuple[int, str, nn.Module]] = {}
    for item in result:
        idx, name, _ = item
        if idx not in by_idx or "language_model" in name:
            by_idx[idx] = item
    return [by_idx[i] for i in sorted(by_idx)]


def find_mlp_modules(model: nn.Module, name_filter: Optional[str] = None) -> List[Tuple[int, str, nn.Module]]:
    """Find gated-MLP modules with gate_proj / up_proj / down_proj."""
    layers = find_decoder_layers(model)
    layer_by_prefix = {name + ".mlp": (idx, name + ".mlp", mod.mlp) for idx, name, mod in layers}
    if layer_by_prefix:
        if name_filter is None:
            return [layer_by_prefix[k] for k in sorted(layer_by_prefix, key=lambda k: layer_by_prefix[k][0])]
        rx = re.compile(name_filter)
        return [v for k, v in layer_by_prefix.items() if rx.search(k)]

    # Fallback for a synthetic/standalone module that has no DecoderLayer wrapper.
    result = []
    rx = re.compile(name_filter) if name_filter else None
    for name, mod in model.named_modules():
        if not name or (rx and not rx.search(name)):
            continue
        if all(hasattr(mod, a) for a in ("gate_proj", "up_proj", "down_proj")):
            m = _LAYER_RE.search(name)
            idx = int(m.group(1)) if m else len(result)
            result.append((idx, name, mod))
    return result


def find_eligible_linears(
    model: nn.Module,
    patterns: Optional[Iterable[str]] = None,
    exclude_patterns: Optional[Iterable[str]] = None,
    layer_indices: Optional[Iterable[int]] = None,
) -> List[Tuple[str, nn.Linear]]:
    """Return nn.Linear modules filtered by regex, layer index and excluding embeddings/lm_head."""
    pats = [re.compile(p) for p in (patterns or [])]
    ex = [re.compile(p) for p in (exclude_patterns or [r"lm_head", r"embed_tokens", r"visual", r"vision"])]
    layer_set = set(layer_indices) if layer_indices is not None else None
    out: List[Tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(p.search(name) for p in ex):
            continue
        if pats and not any(p.search(name) for p in pats):
            continue
        if layer_set is not None:
            m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
            if not m or int(m.group(1)) not in layer_set:
                continue
        out.append((name, mod))
    return out


def module_device(mod: nn.Module) -> torch.device:
    for p in list(mod.parameters()) + list(mod.buffers()):
        if p.device.type != "meta":
            return p.device
    return torch.device("cpu")


def forward_text_hidden(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Run the text backbone only and return last_hidden_state.

    Works for Qwen3_5ForConditionalGeneration (and CausalLM/text-model variants).
    """
    tm = get_text_model(model)
    try:
        emb_dev = tm.embed_tokens.weight.device
        if input_ids.device != emb_dev and emb_dev.type != "meta":
            input_ids = input_ids.to(emb_dev)
    except Exception:
        pass
    out = tm(input_ids=input_ids, use_cache=False, return_dict=True)
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def logits_from_hidden(model: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        tm = get_text_model(model)
        lm_head = getattr(tm, "lm_head", None)
    if lm_head is None:
        raise ValueError("No lm_head found on model")
    try:
        dev = next(lm_head.parameters()).device
        if hidden.device != dev:
            hidden = hidden.to(dev)
    except Exception:
        pass
    return lm_head(hidden)


@torch.no_grad()
def causal_lm_loss(model: nn.Module, input_ids: torch.Tensor, max_logit_tokens: int = 0) -> float:
    """Cross-entropy loss of text backbone + lm_head on a batch of token ids."""
    hidden = forward_text_hidden(model, input_ids)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        lm_head = getattr(get_text_model(model), "lm_head")
    # Compute in chunks over sequence to avoid materializing massive vocab logits.
    if hidden.shape[1] > 1:
        h = hidden[:, :-1, :]
        try:
            lm_dev = next(lm_head.parameters()).device
            if h.device != lm_dev:
                h = h.to(lm_dev)
        except Exception:
            lm_dev = h.device
        labels = input_ids[:, 1:].to(h.device)
    else:
        return 0.0
    total_loss = 0.0
    total_tok = 0
    chunk = max(1, min(h.shape[1], 32)) if max_logit_tokens <= 0 else min(32, max_logit_tokens)
    for start in range(0, h.shape[1], chunk):
        hc = h[:, start:start + chunk, :]
        lc = labels[:, start:start + chunk]
        logits = lm_head(hc).float()
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), lc.reshape(-1), reduction="sum"
        )
        total_loss += float(loss.detach().cpu())
        total_tok += lc.numel()
    return total_loss / max(1, total_tok)


def remove_all_forward_hooks(model: nn.Module) -> None:
    for mod in model.modules():
        mod._forward_hooks.clear()
        mod._forward_pre_hooks.clear()
