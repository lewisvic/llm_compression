# Handover — Qwen Compression Project (updated 2026-12-30 21:38)

## Read first: governing rules
- Goal (user / `/workspace/PROGRESS.md`, `/workspace/compression.md`): validate compression on **Qwen3.5-4B** then **Qwen3.5-9B** against baselines on MMLU-Pro and LiveBench within **5% relative drop** on final evaluation (`strict` tier = 5% relative on every evaluated metric). Blog (`docs/compression.md`) is reference only: Qwen4-35B-A3B (MoE, original 83.93% MMLU / 75.45% LB → size-compressed 81.28% MMLU / 77.75% LB, 56.8B → 4.0B stored params = 14.2× fewer stored params, ~4× less HBM ≈ 4 effective bits/orig param). Dense 4B starts at 0.4725 tier-1 MMLU (less MoE-like redundancy) — do not assume blog ratio reaches guardrails on 4B.
- HF token lives in `/root/.hf_token`. **NEVER print token value or write it into files/logs.** Pass via subshell `export HF_TOKEN="$(cat /root/.hf_token)"` builtin only, `HF_HOME=/workspace/qwen_compression/models/.hf_home`.
- Python: `/venv/main/bin/python` (transformers 5.27.1, torch 2.14.1+cu132). Hardware: 2× RTX 3090 24GB. Do **not** install flash-linear-attention / causal-conv1d (baseline uses reference fallbacks).
- Git: repo at `/workspace/qwen_compression` branch `main`, remote `origin = git@github.com:lewisvic/llm_compression.git`. **Commit regularly at milestones; NEVER run `git push`** (user pushes with their SSH key).

## 1. Loader equivalence — FIXED and verified (do NOT reopen)
- `harness/pipeline.py:load_model_for_compression(model_path, dtype="bfloat16", device_map="cuda:0", attn_implementation=None)` matches `scripts/eval_benchmarks.py:load_model_and_tokenizer` bit-for-bit (logit maxdiff 0.0, 200/200 generated responses character-identical in `results/control_4b_identity_fixed.json` with `guardrail.pass=True`):
  - No `device_map` kwarg forwarded to `from_pretrained` (passing `device_map` enables hub kernels); `model.to(device_map)` after load.
  - No `attn_implementation` override (baseline default = sdpa).
  - `load_compressed_checkpoint` uses `load_state_dict(..., strict=True, assign=True)` — **never `model.to(dtype=...)`** (keeps fp32 `rotary_emb.inv_freq` buffers fp32).
  - Do **not** call `model.tie_weights()` after replacing `embed_tokens`/`lm_head`. Tiny test models: cast parameters only (`for p in model.parameters(): p.data = p.data.to(torch.bfloat16)`).

## 2. Tiered evaluation & guardrails (user workflow, #116)
- `harness/guardrails.py:TIER_POLICIES`:
  - `tier1`: MMLU ≤5% relative drop; LiveBench overall & each category floor `min(0.75*base, base - 0.10)` (generous margin during iteration).
  - `mmlu_only`: checks only `mmlu_pro` (5% relative drop), even when LiveBench present in baseline.
  - `strict`: ≤5% relative drop on **every evaluated metric** — use only for final eval on exact-matched splits.
- Split files (`data/`):
  - Quick 100: `mmlu_pro_100.jsonl`, `livebench_100.jsonl`. Baselines `results/baseline_4b.json` (MMLU 0.55, LB 0.16138), `results/baseline_9b.json` (MMLU 0.59, LB 0.15027). (`results/control_4b_identity*.json` other than `_fixed`, `search_4b_*` are pre-fix invalid — ignore.)
  - **Tier 1**: `mmlu_pro_2000.jsonl` (2000 unique), `livebench_200.jsonl` (200 stratified; disjoint from quick-100). Manifest `data/TIERS.json`.
    - 4B baseline (`results/baseline_4b_tier1.json`): `mmlu_pro` **0.4725** (945/2000; pass ≥898/2000 = 0.448875), `livebench` **0.23746** (floor 0.13746), coding 0.22222 (0.12222), data_analysis 0.2575 (0.1575), IF 0.52880 (0.39660), language 0.21923 (0.11923), math 0.04808, reasoning 0.0 (floors <0).
    - 9B baseline (`results/baseline_9b_tier1.json`): `mmlu_pro` **0.515** (pass limit 0.48925), `livebench` **0.23256** (cats in JSON).
  - **Fast screen**: `mmlu_pro_500.jsonl` (stratified subset of tier-2000, seed 1234). 4B baseline `results/baseline_4b_mmlu500.json`: `mmlu_pro` **0.504** (252/500; `mmlu_only` pass floor **0.4788** = ≥240/500).
- LiveBench pool limit: `data/livebench_test_all.jsonl` has only **1,436 unique questions**; full MMLU-Pro test has 12,032. Final `strict` eval must compute baselines on the exact final splits first (`scripts/run_tier_baseline.py` runs MMLU on GPU 0 and LB on GPU 1 concurrently).

## 3. Method: blog lattice codes + GPTQ (`harness/lattice.py`, `harness/gptq.py`, `harness/stages.py`)
- Lattice: `z ∈ Z^16, ||z||₂² ≤ 280` (9,019,406,024,611,131,553 < 2^63 vectors, verified exact max bound). One `int64` code per 16 weights = 8 bytes/16 weights = **4.0 bits/weight** and **1 stored param per group**. Per-row shared `fp16` scale `s1`. Optional Step-11 residual second code `z2` at `s2 = s1/8` (`codes2` int64) → 2 codes/group ≈ 8 bits/weight, 2 stored params per 16 weights.
- Accounting (blog footnote 1): `storage_stats` counts `codes` (+`codes2`) numel in `stored_params` and `numel*8` bytes in `stored_bytes` + `fp16` scales; non-owning shared `lm_head` (`share_storage_from`, `_non_owning_shared=True`) is excluded from aggregate `account_model` counts (never double counted). `LatticeLinear.dense_weight()` caches decoded dense weights in `self._cache` during `not torch.is_grad_enabled()` for decode speed; `invalidate_cache()` frees it (excluded from accounting — report runtime VRAM separately from stored code bytes). `LatticeEmbedding.forward` decodes only `torch.unique(input_ids)` rows and **never materializes/caches the full embedding table**.
- Tied `embed_tokens` (`model.language_model.embed_tokens`, 1.271GB bf16, row 248044 `pad_token_id` is nonzero — do not zero it) and `lm_head` (separate `nn.Linear`, tied weights): `include_embed_tokens=True, include_lm_head=True, share_embed_lm_head=True` (default) makes `lm_head` a non-owning `LatticeLinear` sharing `embed`'s codes.

### Stage `lattice` (`stage_lattice` in `harness/stages.py`)
Config keys:
- `patterns` (default `_TEXT_LINEAR_PATTERNS` plus visual `attn.(qkv|proj)$`, `mlp.linear_fc[12]$` when `include_visual=True`), `exclude_patterns`, `target_modules`, `min_dim` (default 256, skips `in_proj_a/b` out=32), `layer_indices`, `include_visual` (default False — visual RTN-only on text calib since hooks never fire).
- `method` (`gptq` default / `rtn`), `residual` (default False = 1-code), `residual_patterns`, `residual_layers`, `one_code_patterns`, `one_code_layers` (override `residual`), `scale2_div` (8.0), `target_norm2` (210.0), `damp_pct` (0.05), `refit_scale_h` (default False; refits one `s1` per row minimizing `tr((W-W_hat)H(W-W_hat)^T)` after encoding).
- `sequential` (default False): uses `sequential_layer_gptq` — one initial backbone pass capturing layer inputs (`h0`) & kwargs (excluding `cache`/`past_key_values`/`use_cache`/`cache_position`, tuples handled on CPU then moved per microbatch), then for each decoder layer in order: accumulate H on that layer's inputs from already-quantized earlier layers → quantize that layer's target linears → propagate quantized layer to produce next layer's CPU `h`. Per-layer decoded `_cache` invalidated after propagation. Non-decoder targets (`visual`) fall back to RTN (`H=None`). Non-sequential path uses `collect_hessians` (GPU chunked `addmm` within `gpu_budget_gb`).

### Encoder speed (fixed in `cf5a30f`)
- `compute_cholesky_hinv` is float32-first on GPU (`cholesky` → `cholesky_inverse` → `cholesky(upper=True)`; returns `C` with `CᵀC = H⁻¹`; float64 CPU fallback). ~0.01–0.23s per matrix.
- `_get_fast_ops` compiles `_nib_core` and `_rank_core` with **plain static `torch.compile(..., fullgraph=True, dynamic=False)`** (NO `dynamic=True` which caused ~9ms Dynamo guard overhead per call, and NO `mode="reduce-overhead"` which caused cudagraph re-record churn). Inductor disk cache (`/tmp/torchinductor_root`) persists across processes.
- Initial `s_row` LS scale fit pads to fixed `LS_B = 262144` vector tiles so `_nib_core` compiles only one LS graph (warm at `(262144,16)` + row counts `1024, 2560, 3072, 4096, 8192, 9216`).
- Warm encoding per matrix: 160-group 1c **~0.65s**, 2c+refit **~0.27s**; 576-group `down_proj` 1c **~0.95s**, 2c+refit **~1.0s**; `rel_w_err_1c` on Gaussian ~0.094 (exact match to `nearest_in_ball`). `_cache` on modules invalidated after each stage.

### Exact GPTQ math (settled)
For block-lazy exact GPTQ with `C` = upper Cholesky of `Hinv` (`CᵀC = Hinv`, `Cinv = inv(C)`):
- Within a superblock (width `superblock`, multiple of 16): `wg = Wm[:, c0:c1] - Err_blk[:, :l0] @ C[i1:c0, c0:c1]`.
- Group residual mapped via `Err_loc = (wg - q) @ Cinv[c0:c1, c0:c1]`, stored into `Err_blk[:, l0:l1]`.
- End of superblock: `Wm[:, i2:] -= Err_blk @ C[i1:i2, i2:]`.
- Verified identical (`<1e-16`) to exact per-column GPTQ given identical `Q`. Note `E = W - Q = Err @ C` holds; `E H[:, m:] = 0` does not (tail also quantized).

## 4. Results & current investigation
Round 1 (`results/candidates/r1_4b_lat*.json`, tier-1 MMLU-2000, `mmlu_only`, limit 0.4489):
- `r1_4b_lat1c_all` (1c GPTQ on all text linears, visual missed due to patterns — fixed later, embed/lm_head 1c RTN shared): MMLU **0.3355**, 2.78GB stored (3.27× smaller, 4.90 bits/orig param), 0.602B params (7.54× fewer).
- `r1_4b_lat_down2c_emb2c` (`down_proj` 2c, others 1c, embed 2c RTN shared): MMLU **0.3835**, 3.475GB stored (2.61× smaller, 6.12 bits/orig param), 0.689B params (6.59× fewer).
Mechanistic ablation on MMLU-500 (baseline 0.504, floor 0.4788) isolating subsystems with embeddings/lm_head left bf16 (`scripts/search_candidates.py`, `sequential=true`, 65,536 calib tokens):
- `abl_mlp_1c` (MLP only), `abl_linattn_1c` (`linear_attn` `in_proj_qkv/in_proj_z/out_proj` only), `abl_selfattn_1c` (`self_attn` `q/k/v/o` only), `abl_embed_1c` (`embed_tokens`+shared `lm_head` 1c RTN only). Results in `results/candidates/abl_*.json`, logs `logs/abl_*.log`.

## 5. Dead ends (do NOT retry)
- Per-column budget-reserve lattice GPTQ (`encode_gptq_lattice` — hurts vs RTN).
- `C = Linv.T` or `Hinv` row ratios for cross-column updates (wrong factorization; use `C` upper Cholesky of `Hinv` and `Cinv = inv(C)` inside 16-blocks).
- `torch.compile(..., dynamic=True)` in per-group loop (~9ms/call Dynamo guard overhead); `mode="reduce-overhead"` inside Python group loop with eager ops between calls (cudagraph re-record churn).
- CUPTI `torch.profiler` with CUDA graphs on this container (hangs). Piping `python -u` logs through buffering `grep` when timing.
- Eager `nearest_in_ball` on multi-million vectors in one call (OOM). `del lm._cache` (must use `invalidate_cache()` which sets `self._cache = None`).
- `model.get_base_model()` (not present on `Qwen3_5ForConditionalGeneration` — use `model.model`), `model.tie_weights()` after replacing embeddings.
- Old buggy loader results (`results/search_4b_*`, `results/control_4b_identity.json`).

## 6. Commands
- Candidate run (MMLU-2000 + LB-200 tier1, save checkpoint):
  ```bash
  export HF_HOME=/workspace/qwen_compression/models/.hf_home HF_TOKEN="$(cat /root/.hf_token)"
  python -u scripts/search_candidates.py --model models/Qwen3.5-4B     --stages '[{"stage":"lattice","cfg":{...}}]'     --mmlu-file mmlu_pro_2000.jsonl --livebench-file livebench_200.jsonl     --baseline-json results/baseline_4b_tier1.json --guardrail-tier tier1 --batch-size 8     --save-checkpoint /tmp/cand_ckpt --output results/candidates/<name>.json
  ```
- Reload-verify checkpoint:
  ```bash
  python -m harness.eval_compressed --checkpoint <dir> --model-dir models/Qwen3.5-4B     --baseline-json results/baseline_4b_tier1.json --guardrail --guardrail-tier strict     --mmlu-file mmlu_pro_2000.jsonl --livebench-file livebench_200.jsonl --batch-size 8 --device cuda:0
  ```
- Summarize: `python scripts/summarize_candidates.py results/candidates/<name>.json`
- Tests: `python -m unittest harness.test_lattice harness.test_harness` (18 tests) and `python scripts/test_eval_scoring.py` (8 groups).
