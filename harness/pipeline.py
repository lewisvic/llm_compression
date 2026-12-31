"""Config-driven compression pipeline for Qwen3.5-4B (and tiny test configs).

Example CLI:
  source /venv/main/bin/activate
  cd /workspace/qwen_compression
  export HF_HOME=$PWD/models/.hf_home
  python -m harness.pipeline \
      --model models/Qwen3.5-4B \
      --preset fast \
      --calibration-data data/livebench_100.jsonl \
      --calib-batches 8 --calib-seq-len 256 \
      --out-dir results/fast_run

The pipeline saves a reloadable compressed checkpoint (custom modules +
structure.json + state_dict.pt) and per-stage JSON reports.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from . import interventions as iv
from . import stages as st
from .model_utils import (
    find_decoder_layers,
    find_mlp_modules,
    forward_text_hidden,
    get_module_by_name,
    get_text_model,
    set_module_by_name,
)


# ---------------------------------------------------------------------------
# Stage presets
# ---------------------------------------------------------------------------

PRESETS: Dict[str, List[Dict[str, Any]]] = {
    # Very small run, mainly for smoke tests / tiny models.
    "smoke": [
        {"stage": "prune_mlp", "cfg": {"ratio": 0.1}},
        {"stage": "lowrank_svd", "cfg": {"rank": 32, "max_modules": 4, "max_tokens": 256, "min_dim": 32}},
        {"stage": "sparsify", "cfg": {"sparsity": 0.7, "max_modules": 4, "min_dim": 32}},
        {"stage": "vq", "cfg": {"K": 32, "G": 16, "iters": 4, "max_matrices": 2, "min_dim": 32}},
        {"stage": "distill", "cfg": {"steps": 2, "lr": 1e-4}},
    ],
    # Fast reduced-budget preset intended to finish in minutes on 2x3090.
    "fast": [
        {"stage": "prune_mlp", "cfg": {"ratio": 0.15}},
        {"stage": "lowrank_svd", "cfg": {
            "rank": 256, "max_modules": 8, "max_tokens": 1024, "min_dim": 256,
            "patterns": [r"self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
                         r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$"],
        }},
        {"stage": "sparsify", "cfg": {
            "sparsity": 0.85, "max_modules": 8, "min_dim": 256, "mode": "compact",
            "patterns": [r"mlp\.(gate_proj|up_proj|down_proj)$"],
        }},
        {"stage": "vq", "cfg": {
            "K": 256, "G": 16, "iters": 8, "max_matrices": 2, "min_dim": 256,
            "patterns": [r"self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
                         r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$"],
        }},
        {"stage": "distill", "cfg": {"steps": 10, "lr": 1e-4, "max_batches": 4}},
    ],
    # More aggressive size-oriented preset (still bounded; override via --stages).
    "size": [
        {"stage": "prune_mlp", "cfg": {"ratio": 0.20}},
        {"stage": "lowrank_svd", "cfg": {
            "rank": 128, "max_modules": 16, "max_tokens": 1024, "min_dim": 256,
            "patterns": [r"self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
                         r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$",
                         r"mlp\.(gate_proj|up_proj|down_proj)$"],
        }},
        {"stage": "sparsify", "cfg": {
            "sparsity": 0.90, "max_modules": 16, "min_dim": 256, "mode": "compact",
            "patterns": [r"mlp\.(gate_proj|up_proj|down_proj)$"],
        }},
        {"stage": "vq", "cfg": {
            "K": 512, "G": 16, "iters": 8, "max_matrices": 8, "min_dim": 256,
            "patterns": [r"self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
                         r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$"],
        }},
        {"stage": "distill", "cfg": {"steps": 30, "lr": 1e-4, "max_batches": 8}},
    ],
    # Speed-oriented allocation: attention low-rank + VQ, plus pruning/recovery.
    "speed": [
        {"stage": "prune_mlp", "cfg": {"ratio": 0.15}},
        {"stage": "lowrank_svd", "cfg": {
            "rank": 128, "max_modules": 16, "max_tokens": 1024, "min_dim": 256,
            "patterns": [r"self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
                         r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$"],
        }},
        {"stage": "vq", "cfg": {
            "K": 512, "G": 16, "iters": 8, "max_matrices": 8, "min_dim": 256,
            "patterns": [r"self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
                         r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$"],
        }},
        {"stage": "distill", "cfg": {"steps": 20, "lr": 1e-4, "max_batches": 8}},
    ],
}


def _parse_value(v: str) -> Any:
    v = v.strip()
    try:
        return json.loads(v)
    except Exception:
        low = v.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low == "none":
            return None
        return v


def parse_stage_spec(spec: str) -> List[Dict[str, Any]]:
    """Parse 'name:k=v,k=v;name2:...' or a JSON array of {stage, cfg} objects into stage specs."""
    s = spec.strip()
    if s.startswith("["):
        arr = json.loads(s)
        out_j: List[Dict[str, Any]] = []
        for item in arr:
            if not isinstance(item, dict) or "stage" not in item:
                raise ValueError(f"JSON stage item must be an object with 'stage': {item!r}")
            cfg = item.get("cfg", item.get("config", {}))
            out_j.append({"stage": str(item["stage"]), "cfg": dict(cfg or {})})
        return out_j
    out = []
    for entry in spec.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        if ":" in entry:
            name, kv = entry.split(":", 1)
            cfg: Dict[str, Any] = {}
            # Split commas that are not inside [] or {}
            parts = []
            depth = 0
            cur = ""
            for ch in kv:
                if ch in "[{":
                    depth += 1
                elif ch in "]}":
                    depth -= 1
                if ch == "," and depth == 0:
                    parts.append(cur)
                    cur = ""
                else:
                    cur += ch
            if cur.strip():
                parts.append(cur)
            for p in parts:
                if "=" in p:
                    k, val = p.split("=", 1)
                    cfg[k.strip()] = _parse_value(val)
            out.append({"stage": name.strip(), "cfg": cfg})
        else:
            out.append({"stage": entry, "cfg": {}})
    return out


def resolve_stages(preset: Optional[str], spec: Optional[str]) -> List[Dict[str, Any]]:
    if spec:
        # Allow --stages fast/smoke/etc. as a shorthand too.
        if spec.strip() in PRESETS:
            return [dict(s, cfg=dict(s["cfg"])) for s in PRESETS[spec.strip()]]
        return parse_stage_spec(spec)
    if preset is None:
        preset = "fast"
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset}; available: {sorted(PRESETS)}")
    return [dict(s, cfg=dict(s["cfg"])) for s in PRESETS[preset]]


# ---------------------------------------------------------------------------
# Checkpoint save / reload with custom modules
# ---------------------------------------------------------------------------


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items() if k != "module"}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    return str(obj)


def build_structure_manifest(model: nn.Module) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {"custom_modules": {}, "mlp_intermediate": {}, "dtype": str(next(model.parameters()).dtype)}
    for name, mod in model.named_modules():
        if isinstance(mod, iv.CUSTOM_MODULE_TYPES):
            entry: Dict[str, Any] = {
                "kind": mod.storage_stats()["kind"],
                "in_features": int(mod.in_features),
                "out_features": int(mod.out_features),
                "bias": mod.bias is not None,
            }
            if isinstance(mod, iv.FactorizedLinear):
                entry["rank"] = int(mod.rank)
            elif isinstance(mod, iv.SparseLinear):
                entry["nnz"] = int(mod.nnz)
                entry["index_dtype"] = str(mod.indices.dtype).replace("torch.", "")
                entry["weight_dtype"] = str(mod.values.dtype).replace("torch.", "")
            elif isinstance(mod, iv.VQLinear):
                entry["group_size"] = int(mod.group_size)
                entry["rank"] = int(mod.rank)
                entry["perm_bits"] = int(mod.perm_bits)
                entry["id_dtype"] = str(mod.template_ids.dtype).replace("torch.", "")
                entry["codebook_dtype"] = str(mod.codebook.dtype).replace("torch.", "")
                entry["n_groups"] = int(mod.n_groups)
            elif isinstance(mod, iv.Int8Linear):
                entry["weight_dtype"] = str(mod.bias.dtype).replace("torch.", "") if mod.bias is not None else "float16"
            elif isinstance(mod, iv.GroupInt8Linear):
                entry["weight_dtype"] = str(mod.bias.dtype).replace("torch.", "") if mod.bias is not None else "float16"
                entry["group_size"] = int(mod.group_size)
            elif isinstance(mod, iv.LatticeLinear):
                entry["group_size"] = int(mod.group_size)
                entry["residual"] = bool(mod.residual)
                entry["scale2_div"] = float(mod.scale2_div)
                entry["weight_dtype"] = mod.weight_dtype_str
                if mod._non_owning_shared and mod._shared_source_name:
                    entry["shared_from"] = mod._shared_source_name
            elif isinstance(mod, iv.LatticeEmbedding):
                entry["num_embeddings"] = int(mod.num_embeddings)
                entry["embedding_dim"] = int(mod.embedding_dim)
                entry["group_size"] = int(mod.group_size)
                entry["residual"] = bool(mod.residual)
                entry["scale2_div"] = float(mod.scale2_div)
                entry["padding_idx"] = mod.padding_idx
                entry["weight_dtype"] = mod.weight_dtype_str
                if mod._non_owning_shared and mod._shared_source_name:
                    entry["shared_from"] = mod._shared_source_name
            elif isinstance(mod, iv.GroupInt4Linear):
                entry["group_size"] = int(mod.group_size)
                entry["weight_dtype"] = mod.weight_dtype_str
            manifest["custom_modules"][name] = entry
        if all(hasattr(mod, a) for a in ("gate_proj", "up_proj", "down_proj")):
            try:
                manifest["mlp_intermediate"][name] = int(mod.gate_proj.out_features)
            except Exception:
                pass
    manifest["model_class"] = model.__class__.__name__
    manifest["model_module"] = model.__class__.__module__
    return manifest


def _dtype_from_str(s: str) -> torch.dtype:
    return getattr(torch, s.replace("torch.", ""))


@torch.no_grad()
def save_compressed_checkpoint(model: nn.Module, ckpt_dir: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    os.makedirs(ckpt_dir, exist_ok=True)
    # Save config + generation_config so reload matches the original generation defaults.
    try:
        cfg = model.config
        cfg.save_pretrained(ckpt_dir)
    except Exception:
        with open(os.path.join(ckpt_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(model.config.to_dict(), f, indent=2)
    try:
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.save_pretrained(ckpt_dir)
    except Exception:
        pass
    structure = build_structure_manifest(model)
    with open(os.path.join(ckpt_dir, "structure.json"), "w", encoding="utf-8") as f:
        json.dump(structure, f, indent=2)

    # Save state dict preserving shared/tied storage and avoiding duplicate copies.
    raw_sd = model.state_dict()
    cpu_by_storage: Dict[Any, torch.Tensor] = {}
    sd_cpu: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if v.device.type == "meta":
            continue
        key = (v.data_ptr(), tuple(v.shape), tuple(v.stride()), v.dtype)
        if key in cpu_by_storage:
            sd_cpu[k] = cpu_by_storage[key]
        else:
            c = v.detach().to(device="cpu").contiguous()
            cpu_by_storage[key] = c
            sd_cpu[k] = c
    sd_path = os.path.join(ckpt_dir, "state_dict.pt")
    torch.save(sd_cpu, sd_path)
    acct = st.account_model(model)
    manifest = {
        "format": "qwen_compression_harness_v1",
        "structure": structure,
        "accounting": {k: v for k, v in acct.items() if k != "custom_modules"},
        "state_dict_keys": len(sd_cpu),
        "state_dict_file_bytes": os.path.getsize(sd_path),
        "extra": _jsonable(extra or {}),
    }
    with open(os.path.join(ckpt_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def _construct_model_from_config(ckpt_dir: str, manifest: Dict[str, Any]) -> nn.Module:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(ckpt_dir)
    module_name = manifest["structure"].get("model_module", "")
    class_name = manifest["structure"].get("model_class", "")
    cls = None
    try:
        mod = importlib.import_module(module_name)
        cls = getattr(mod, class_name)
    except Exception:
        cls = None
    if cls is None:
        from transformers import AutoModelForImageTextToText
        cls = AutoModelForImageTextToText
    try:
        from accelerate import init_empty_weights
        # Only parameters are meta; non-persistent buffers (e.g. RoPE inv_freq) are
        # computed normally on CPU because they are absent from state_dict.
        with init_empty_weights(include_buffers=False):
            model = cls(config)
    except Exception:
        try:
            with torch.device("meta"):
                model = cls(config)
        except Exception:
            # Some configs/post_init paths don't support meta; fall back to CPU random init.
            model = cls(config)
    return model


@torch.no_grad()
def load_compressed_checkpoint(ckpt_dir: str, device: str = "cpu", dtype: Optional[torch.dtype] = None) -> nn.Module:
    with open(os.path.join(ckpt_dir, "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    structure = manifest["structure"]
    model = _construct_model_from_config(ckpt_dir, manifest)
    default_dtype = _dtype_from_str(structure.get("dtype", "float32"))
    is_meta = next(model.parameters()).device.type == "meta"

    # Rebuild pruned MLP shapes (metadata attributes are preserved through meta context).
    ctx = torch.device("meta") if is_meta else torch.device("cpu")
    with ctx:
        mlp_targets = structure.get("mlp_intermediate", {})
        if mlp_targets:
            for idx, lname, mlp in find_mlp_modules(model):
                if lname not in mlp_targets:
                    continue
                k = int(mlp_targets[lname])
                gate, up, down = mlp.gate_proj, mlp.up_proj, mlp.down_proj
                if gate.out_features != k:
                    new_gate = nn.Linear(gate.in_features, k, bias=gate.bias is not None,
                                         dtype=default_dtype, device=ctx)
                    new_up = nn.Linear(up.in_features, k, bias=up.bias is not None,
                                       dtype=default_dtype, device=ctx)
                    new_down = nn.Linear(k, down.out_features, bias=down.bias is not None,
                                         dtype=default_dtype, device=ctx)
                    mlp.gate_proj = new_gate
                    mlp.up_proj = new_up
                    mlp.down_proj = new_down
                    if hasattr(mlp, "intermediate_size"):
                        mlp.intermediate_size = k

        # Replace custom modules with placeholder modules (tightly matching state_dict shapes/dtypes).
        for name, entry in structure.get("custom_modules", {}).items():
            kind = entry["kind"]
            in_f, out_f = int(entry["in_features"]), int(entry["out_features"])
            bias = bool(entry.get("bias", False))
            if kind == "factorized":
                mod = iv.FactorizedLinear(in_f, out_f, int(entry["rank"]), bias=bias, dtype=default_dtype, device=ctx)
            elif kind == "sparse_compact":
                mod = iv.SparseLinear(
                    in_f, out_f, int(entry["nnz"]), bias=bias, dtype=default_dtype, device=ctx,
                    index_dtype=_dtype_from_str(entry.get("index_dtype", "int32")),
                )
                if entry.get("weight_dtype"):
                    mod.values = nn.Parameter(torch.zeros(int(entry["nnz"]), dtype=_dtype_from_str(entry["weight_dtype"]), device=ctx))
            elif kind == "vq_permutation":
                g = int(entry["group_size"])
                rank = int(entry["rank"])
                cb_dt = _dtype_from_str(entry.get("codebook_dtype", "bfloat16" if default_dtype == torch.bfloat16 else "float32"))
                mod = iv.VQLinear(
                    in_f, out_f, g, rank, bias=bias, dtype=cb_dt, device=ctx,
                    perm_bits=int(entry.get("perm_bits", iv.permutation_bits(g))),
                    id_dtype=_dtype_from_str(entry.get("id_dtype", "uint16")),
                )
            elif kind == "int8_row":
                mod = iv.Int8Linear(in_f, out_f, bias=bias, dtype=default_dtype, device=ctx)
            elif kind == "int8_group":
                mod = iv.GroupInt8Linear(
                    in_f, out_f, int(entry.get("group_size", 128)),
                    bias=bias, dtype=default_dtype, device=ctx,
                )
            elif kind == "lattice":
                mod = iv.LatticeLinear(
                    in_f, out_f, int(entry.get("group_size", 16)),
                    residual=bool(entry.get("residual", False)),
                    scale2_div=float(entry.get("scale2_div", 8.0)),
                    bias=bias, weight_dtype=_dtype_from_str(entry.get("weight_dtype", "bfloat16")), device=ctx,
                )
            elif kind == "lattice_embedding":
                mod = iv.LatticeEmbedding(
                    int(entry["num_embeddings"]), int(entry["embedding_dim"]),
                    group_size=int(entry.get("group_size", 16)),
                    residual=bool(entry.get("residual", False)),
                    scale2_div=float(entry.get("scale2_div", 8.0)),
                    weight_dtype=_dtype_from_str(entry.get("weight_dtype", "bfloat16")),
                    padding_idx=entry.get("padding_idx"), device=ctx,
                )
            elif kind == "int4_group_packed":
                mod = iv.GroupInt4Linear(
                    in_f, out_f, int(entry.get("group_size", 64)),
                    bias=bias, weight_dtype=_dtype_from_str(entry.get("weight_dtype", "bfloat16")), device=ctx,
                )
            else:
                raise ValueError(f"unknown custom module kind {kind}")
            set_module_by_name(model, name, mod)

    sd_path = os.path.join(ckpt_dir, "state_dict.pt")
    state = torch.load(sd_path, map_location="cpu", weights_only=True)
    # assign=True preserves the exact saved parameter dtypes (including fp32 codebooks/
    # sparse values if saved that way) and replaces meta parameters in-place.
    model.load_state_dict(state, strict=True, assign=True)

    # IMPORTANT: do NOT use model.to(dtype=...), which casts non-persistent float32
    # buffers such as rotary_emb.inv_freq to bf16 and diverges from from_pretrained.
    # Only cast parameters (never buffers) if an explicit dtype override was requested
    # and differs from the saved parameter dtype; by default keep exact saved dtypes.
    if dtype is not None and dtype != default_dtype:
        for p in model.parameters():
            if p.is_floating_point() and p.dtype != dtype:
                p.data = p.data.to(dtype=dtype)

    # Attach saved generation_config if present so greedy decoding matches baseline.
    try:
        from transformers import GenerationConfig
        gen_cfg_path = os.path.join(ckpt_dir, "generation_config.json")
        if os.path.exists(gen_cfg_path) and getattr(model, "generation_config", None) is not None:
            model.generation_config = GenerationConfig.from_pretrained(ckpt_dir)
    except Exception:
        pass

    model.eval()
    if device and device != "cpu":
        if device == "auto":
            if torch.cuda.is_available():
                try:
                    free, _ = torch.cuda.mem_get_info(0)
                    nbytes = sum(p.numel() * p.element_size() for p in model.parameters())
                    if nbytes < free * 0.8:
                        model.to("cuda:0")
                except Exception:
                    pass
        else:
            model.to(device)

    # Re-link shared code buffers (e.g. tied embed_tokens / lm_head) so storage is shared once.
    for name, entry in structure.get("custom_modules", {}).items():
        src_name = entry.get("shared_from")
        if src_name:
            src_mod = model.get_submodule(src_name)
            mod = model.get_submodule(name)
            if hasattr(mod, "share_storage_from") and isinstance(src_mod, (iv.LatticeLinear, iv.LatticeEmbedding)):
                mod.share_storage_from(src_mod, src_name)
    return model


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------


def _default_distill_targets(model: nn.Module, stage_list: Sequence[Dict[str, Any]]) -> List[int]:
    layers = find_decoder_layers(model)
    if not layers:
        return []
    max_idx = max(i for i, _, _ in layers)
    targets: List[int] = []
    for st_spec in stage_list:
        if st_spec["stage"] not in ("distill", "distill_recover"):
            continue
        cfg = st_spec.get("cfg", {})
        li = cfg.get("layer_indices", cfg.get("layers"))
        if li is None:
            targets.append(max_idx)
        else:
            if isinstance(li, str):
                li = [int(x.strip()) for x in li.split(",") if x.strip()]
            targets.extend(int(x) for x in li)
    return sorted(set(targets))


def _call_fidelity_fn(fn: Callable, model, stage_name: str, report: Dict[str, Any]) -> Any:
    try:
        return fn(model=model, stage=stage_name, report=report)
    except TypeError:
        try:
            return fn(model, stage_name, report)
        except TypeError:
            return fn(model, stage_name)


def run_compression_core(
    model: nn.Module,
    stage_list: Sequence[Dict[str, Any]],
    batches: Sequence[torch.Tensor],
    out_dir: str,
    eval_batches: Optional[Sequence[torch.Tensor]] = None,
    max_eval_batches: int = 2,
    measure_speed: bool = False,
    speed_input: Optional[torch.Tensor] = None,
    speed_max_new_tokens: int = 16,
    fidelity_fn: Optional[Callable] = None,
    baseline_scores: Optional[Dict[str, Any]] = None,
    max_relative_drop: float = 0.05,
    stop_on_guardrail_fail: bool = False,
    save_stage_checkpoints: bool = False,
    seed: int = 0,
    verbose: bool = True,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    baseline_acct = st.account_model(model)
    baseline_acct_small = {k: v for k, v in baseline_acct.items() if k != "custom_modules"}
    with open(os.path.join(out_dir, "baseline_accounting.json"), "w", encoding="utf-8") as f:
        json.dump(_jsonable(baseline_acct_small), f, indent=2)

    eb = list(eval_batches) if eval_batches is not None else list(batches)
    eb = eb[:max_eval_batches] if max_eval_batches and max_eval_batches > 0 else []
    baseline_loss = None
    if eb:
        try:
            losses = [st.causal_lm_loss(model, b) for b in eb]
            baseline_loss = sum(losses) / len(losses)
        except Exception as e:
            baseline_loss = None
    baseline_speed = None
    if measure_speed and speed_input is not None:
        baseline_speed = st.measure_decode_speed(model, speed_input, speed_max_new_tokens)

    # Capture teacher hidden states on probe batches before any edits if distill/recover present.
    context: Dict[str, Any] = {}
    distill_targets = _default_distill_targets(model, stage_list)
    if distill_targets:
        context["teacher_targets"] = st.collect_layer_outputs(model, batches, distill_targets, storage_dtype=torch.float32)
    rec_cfgs = [s.get("cfg", {}) for s in stage_list if s.get("stage") in ("recover", "recover_scales", "distill_scales")]
    if rec_cfgs and batches:
        max_tb = max(int(c.get("max_teacher_batches", len(batches))) for c in rec_cfgs)
        topk = max(int(c.get("teacher_topk", 256)) for c in rec_cfgs)
        context["recovery_teacher"] = iv.collect_recovery_teacher(model, batches[:max_tb], topk=topk)
    context["calibration_batches"] = batches

    _print = (lambda *a, **k: print(*a, **k)) if verbose else (lambda *a, **k: None)
    stage_reports = []
    t_start = time.time()
    for si, spec in enumerate(stage_list):
        stage_name = spec["stage"]
        cfg = dict(spec.get("cfg", {}))
        _print(f"[pipeline] stage {si+1}/{len(stage_list)}: {stage_name} cfg={cfg}")
        t0 = time.time()
        try:
            stage_report = st.run_stage(model, batches, stage_name, cfg, context=context)
            stage_error = None
        except Exception as e:
            import traceback
            stage_error = traceback.format_exc()
            stage_report = {"stage": stage_name, "config": cfg, "error": repr(e), "traceback": stage_error,
                            "elapsed_s": time.time() - t0}
            _print(f"[pipeline] ERROR in {stage_name}: {e}")
        # Clear custom-module dense caches after edits.
        for mod in model.modules():
            if hasattr(mod, "invalidate_cache"):
                mod.invalidate_cache()
        acct = st.account_model(model)
        summary = st.summarize_accounting(acct, baseline_acct)
        loss_proxy = None
        if eb:
            try:
                losses = [st.causal_lm_loss(model, b) for b in eb]
                loss_proxy = sum(losses) / len(losses)
            except Exception as e:
                loss_proxy = None
        wrapper = {
            "stage_index": si + 1,
            "stage": stage_name,
            "config": cfg,
            "stage_report": stage_report,
            "accounting": {k: v for k, v in acct.items() if k != "custom_modules"},
            "accounting_summary": summary,
            "calibration_loss_proxy": loss_proxy,
            "baseline_calibration_loss_proxy": baseline_loss,
            "cuda_memory": st.cuda_memory_snapshot(),
            "wall_elapsed_s": time.time() - t0,
        }
        if stage_error:
            wrapper["stage_error"] = stage_error
        # Fidelity callback / guardrail
        if fidelity_fn is not None:
            try:
                fid = _call_fidelity_fn(fidelity_fn, model, stage_name, wrapper)
                wrapper["fidelity"] = fid
                if baseline_scores is not None and isinstance(fid, dict):
                    guard = st.check_fidelity_guardrail(baseline_scores, fid, max_relative_drop=max_relative_drop)
                    wrapper["guardrail"] = guard
                    if not guard["pass"] and stop_on_guardrail_fail:
                        wrapper["stopped_by_guardrail"] = True
                        stage_reports.append(wrapper)
                        out_path = os.path.join(out_dir, f"stage_{si+1:02d}_{stage_name}.json")
                        with open(out_path, "w", encoding="utf-8") as f:
                            json.dump(_jsonable(wrapper), f, indent=2)
                        break
            except Exception as e:
                wrapper["fidelity_error"] = repr(e)
        stage_reports.append(wrapper)
        out_path = os.path.join(out_dir, f"stage_{si+1:02d}_{stage_name}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(_jsonable(wrapper), f, indent=2)
        _print(
            f"[pipeline]   done in {wrapper['wall_elapsed_s']:.1f}s | params={summary['current_params']} "
            f"({summary['param_reduction_pct']:.2f}% off) bytes={summary['current_bytes']} "
            f"({summary['byte_reduction_pct']:.2f}% off) loss_proxy={loss_proxy}"
        )
        if save_stage_checkpoints:
            try:
                save_compressed_checkpoint(
                    model, os.path.join(out_dir, "checkpoints", f"stage_{si+1:02d}_{stage_name}"),
                    extra={"stage_index": si + 1, "stage": stage_name},
                )
            except Exception as e:
                _print(f"[pipeline] stage checkpoint save failed: {e}")

    final_acct = st.account_model(model)
    final_summary = st.summarize_accounting(final_acct, baseline_acct)
    final_loss = None
    if eb:
        try:
            losses = [st.causal_lm_loss(model, b) for b in eb]
            final_loss = sum(losses) / len(losses)
        except Exception:
            final_loss = None
    final_speed = None
    if measure_speed and speed_input is not None:
        final_speed = st.measure_decode_speed(model, speed_input, speed_max_new_tokens)
    ckpt_dir = os.path.join(out_dir, "checkpoint")
    ckpt_manifest = save_compressed_checkpoint(
        model, ckpt_dir,
        extra={"stage_reports": [os.path.basename(f"stage_{i+1:02d}_{s['stage']}.json") for i, s in enumerate(stage_list)],
               "final_summary": final_summary},
    )
    result = {
        "out_dir": out_dir,
        "checkpoint_dir": ckpt_dir,
        "stages": [{"stage": s["stage"], "config": s.get("cfg", {})} for s in stage_list],
        "baseline_accounting": baseline_acct_small,
        "final_accounting": {k: v for k, v in final_acct.items() if k != "custom_modules"},
        "final_accounting_summary": final_summary,
        "baseline_calibration_loss_proxy": baseline_loss,
        "final_calibration_loss_proxy": final_loss,
        "baseline_speed": baseline_speed,
        "final_speed": final_speed,
        "checkpoint_manifest": ckpt_manifest,
        "stage_reports": stage_reports,
        "total_elapsed_s": time.time() - t_start,
    }
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(_jsonable(result), f, indent=2)
    return result


# ---------------------------------------------------------------------------
# Model / tokenizer loading and CLI
# ---------------------------------------------------------------------------


def load_model_for_compression(
    model_path: str,
    dtype: str = "bfloat16",
    device_map: Optional[str] = None,
    attn_implementation: Optional[str] = None,
) -> nn.Module:
    """Load model with baseline-equivalent numerics by default.

    Passing device_map='cuda:N' to transformers.from_pretrained enables hub kernels
    (_kernels_device='cuda:N'), which changes numerics vs the baseline loader.
    Therefore single-device targets like 'cuda:0' are applied via model.to(device)
    after loading without device_map, matching scripts/eval_benchmarks.py.
    Only 'auto' or dict device maps are forwarded to from_pretrained.
    """
    from transformers import AutoModelForImageTextToText

    dt = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }[dtype]
    kwargs: Dict[str, Any] = {
        "dtype": dt,
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    forward_device_map = isinstance(device_map, dict) or device_map == "auto"
    if forward_device_map:
        kwargs["device_map"] = device_map
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation

    model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs)
    model.eval()
    if not forward_device_map and device_map and device_map != "none" and device_map != "cpu":
        model.to(device_map)
    return model


def load_tokenizer(model_path: str):
    """Match scripts/eval_benchmarks.py tokenizer loading (AutoProcessor -> tokenizer)."""
    from transformers import AutoProcessor, AutoTokenizer

    tokenizer = None
    try:
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        tokenizer = getattr(processor, "tokenizer", None)
    except Exception:
        tokenizer = None
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def _load_callback(spec: str) -> Callable:
    if ":" not in spec:
        raise ValueError("callback spec must be path/to/file.py:function_name")
    path, fn_name = spec.rsplit(":", 1)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    mod_name = "fidelity_cb_" + str(abs(hash(os.path.abspath(path))))
    module_spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(mod)
    return getattr(mod, fn_name)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Qwen3.5 compression harness pipeline")
    p.add_argument("--model", default="models/Qwen3.5-4B", help="Local HF model directory or hub id")
    p.add_argument("--preset", default="fast", choices=sorted(PRESETS.keys()),
                   help="Stage preset (fast runs in minutes on 2x3090)")
    p.add_argument("--stages", default=None,
                   help="Explicit stage spec, e.g. 'prune_mlp:ratio=0.15;svd:rank=128,max_modules=8;sparsify:sparsity=0.85;vq:K=256,max_matrices=2;distill:steps=10'")
    p.add_argument("--calibration-data", default=None,
                   help="JSONL/text corpus (defaults to builtin corpus). e.g. data/livebench_100.jsonl")
    p.add_argument("--calib-seq-len", type=int, default=256)
    p.add_argument("--calib-batches", type=int, default=8)
    p.add_argument("--calib-batch-size", type=int, default=1)
    p.add_argument("--tokenizer", default=None, help="Tokenizer path (default: --model)")
    p.add_argument("--out-dir", default="results/compression_run")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device-map", default="cuda:0",
                   help="'cuda:0' (default-equivalent, no hub kernels), 'auto' (sharded), or 'none'")
    p.add_argument("--attn-implementation", default=None)
    p.add_argument("--eval-batches", type=int, default=2,
                   help="Number of calibration batches used for loss proxy after each stage (0 disables)")
    p.add_argument("--measure-speed", action="store_true")
    p.add_argument("--speed-tokens", type=int, default=16)
    p.add_argument("--fidelity-callback", default=None, help="path.py:function called as fn(model=..., stage=..., report=...)")
    p.add_argument("--baseline-scores-json", default=None)
    p.add_argument("--max-relative-drop", type=float, default=0.05)
    p.add_argument("--stop-on-guardrail-fail", action="store_true")
    p.add_argument("--save-stage-checkpoints", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-calibration-batches", action="store_true",
                   help="Save tokenized calibration batches for provenance/reproducibility")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    stage_list = resolve_stages(args.preset, args.stages)
    print(f"[pipeline] model={args.model} stages={[s['stage'] for s in stage_list]}")
    t0 = time.time()
    model = load_model_for_compression(
        args.model, dtype=args.dtype, device_map=args.device_map,
        attn_implementation=args.attn_implementation,
    )
    print(f"[pipeline] loaded model in {time.time()-t0:.1f}s")
    tok_path = args.tokenizer or args.model
    try:
        tokenizer = load_tokenizer(tok_path)
    except Exception as e:
        print(f"[pipeline] tokenizer load failed ({e}); using whitespace byte fallback")
        tokenizer = None
    texts = st.load_calibration_texts(args.calibration_data)
    if tokenizer is not None:
        batches = st.prepare_calibration_batches(
            tokenizer, texts, seq_len=args.calib_seq_len,
            num_batches=args.calib_batches, batch_size=args.calib_batch_size, seed=args.seed,
        )
    else:
        # Crude fallback: map characters to small token ids.
        joined = "\n".join(texts)
        ids = [min(127, ord(ch)) + 1 for ch in joined]
        need = args.calib_batches * args.calib_batch_size * args.calib_seq_len
        while len(ids) < need:
            ids += ids
        batches = [
            torch.tensor([ids[i * args.calib_seq_len:(i + 1) * args.calib_seq_len]], dtype=torch.long)
            for i in range(args.calib_batches * args.calib_batch_size)
        ]
    if args.save_calibration_batches:
        os.makedirs(args.out_dir, exist_ok=True)
        torch.save(batches, os.path.join(args.out_dir, "calibration_batches.pt"))
    print(f"[pipeline] calibration: {len(texts)} texts -> {len(batches)} batches of shape {tuple(batches[0].shape)}")

    fidelity_fn = _load_callback(args.fidelity_callback) if args.fidelity_callback else None
    baseline_scores = None
    if args.baseline_scores_json:
        with open(args.baseline_scores_json, "r", encoding="utf-8") as f:
            baseline_scores = json.load(f)

    result = run_compression_core(
        model=model,
        stage_list=stage_list,
        batches=batches,
        out_dir=args.out_dir,
        eval_batches=batches,
        max_eval_batches=args.eval_batches,
        measure_speed=args.measure_speed,
        speed_input=batches[0] if batches else None,
        speed_max_new_tokens=args.speed_tokens,
        fidelity_fn=fidelity_fn,
        baseline_scores=baseline_scores,
        max_relative_drop=args.max_relative_drop,
        stop_on_guardrail_fail=args.stop_on_guardrail_fail,
        save_stage_checkpoints=args.save_stage_checkpoints,
        seed=args.seed,
    )
    print(f"[pipeline] complete in {result['total_elapsed_s']:.1f}s -> {args.out_dir}")
    print(f"[pipeline] final: params={result['final_accounting_summary']['current_params']} "
          f"({result['final_accounting_summary']['param_reduction_pct']:.2f}% reduction), "
          f"bytes={result['final_accounting_summary']['current_bytes']} "
          f"({result['final_accounting_summary']['byte_reduction_pct']:.2f}% reduction), "
          f"checkpoint={result['checkpoint_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
