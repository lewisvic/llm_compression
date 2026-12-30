# Qwen3.5 Compression Handover (updated after loader fix, lattice GPTQ & tier guardrails)

## 1. Goal, reference and rules
- Goal: validate compression on **Qwen3.5-4B**, then **Qwen3.5-9B**, on **MMLU-Pro** and **LiveBench** (every category).
  - Final fidelity target (`/workspace/PROGRESS.md`, `docs/compression.md`): within **5%** of baseline (`strict` = ≤5% relative drop on MMLU-Pro and every LiveBench category).
  - Blog reference (`docs/compression.md`, Qwen4-35B-A3B): 56.8B → 4.0B stored params (**14.2× fewer stored params**), **~4× less HBM (~4 bits/orig param)**, within 5%. Reference, not yet achieved.
- **Iteration workflow (user-directed, replaces uniform 5% during iteration):**
  - Iterate on **2,000 MMLU-Pro + 200 LiveBench** (`data/mmlu_pro_2000.jsonl`, `data/livebench_200.jsonl`, stratified seed 1234, disjoint from quick-100).
  - `tier1` guardrail: MMLU ≤5% relative drop; LiveBench generous margin — pass if `new >= min(0.75*base, base - 0.10)` (i.e. within 25% relative OR 0.10 absolute, whichever is more lenient).
  - `mmlu_only` guardrail: only MMLU checked (≤5% relative) for fast sanity checks (`--benchmarks mmlu_pro`).
  - `strict` guardrail: ≤5% relative on every evaluated metric — reserved for **final evaluation** (requires baseline computed on the exact final split files).
  - Policies live in `harness/guardrails.py` (`TIER_POLICIES`, `compute_guardrail`), backed by extended `check_fidelity_guardrail` in `harness/stages.py`.
- **HF token safety (mandatory):** token is at `/root/.hf_token`; **never print its value or write it to files/logs** (also never on `ps` argv — use subshell `export HF_TOKEN="$(cat /root/.hf_token)"` builtin). Use `HF_HOME=/workspace/qwen_compression/models/.hf_home`.
- Host: 2× RTX 3090 24GB, 503GB RAM, 64GB overlay (~34GB free). Python: `/venv/main/bin/python` (torch 2.14.1+cu132, transformers 5.27.1). All work in `/workspace/qwen_compression`.
- **Git:** repo on branch `main`, remote `origin = git@github.com:lewisvic/llm_compression.git`. **User pushes — agent never runs `git push`.** Keep commits up to date at milestones. `.gitignore` excludes models, checkpoints, `*.pt`, `*.safetensors`, logs, third_party, `.env*`, tokens.

## 2. Loader numerical equivalence — FIXED and settled (do not reopen)
- Root causes fixed in `harness/pipeline.py`:
  1. Passing `device_map="cuda:0"` to `from_pretrained` enabled fused hub kernels. Fix: load via `AutoModelForImageTextToText.from_pretrained(path, dtype=..., low_cpu_mem_usage=True, trust_remote_code=True)` (no `device_map` kwarg, no `attn_implementation` override → sdpa) then `model.to(device)`. `load_model_for_compression(..., device_map="cuda:0")` is baseline-equivalent (`maxdiff 0.0`).
  2. `model.to(dtype=...)` cast non-persistent rotary buffers (`rotary_emb.inv_freq`, `.original_inv_freq`, visual equivalents — normally **fp32**) to bf16. Fix: `load_compressed_checkpoint` uses `load_state_dict(..., strict=True, assign=True)` and `.to(device)` only — never `.to(dtype)` on the model.
- Tokenizer parity via `load_tokenizer` (`AutoProcessor`→`.tokenizer`, left padding), `generation_config` saved and restored.
- Identity control passed: `results/control_4b_identity_fixed.json` (`guardrail.pass=True`, 200/200 generated responses identical to `results/baseline_4b.json`).
- **Baseline numerical path uses reference PyTorch fallbacks for `causal_conv1d` / `chunk_gated_delta_rule` — do NOT install flash-linear-attention or causal-conv1d kernels for evaluation.**

## 3. Verified baselines
- Quick-100 (batch 8 for 4B, batch 4 for 9B; greedy, `enable_thinking=False`, MMLU max_new=32, LB max_new=256):
  - 4B `results/baseline_4b.json`: MMLU **0.55**, LB **0.16138** (coding 0, data 0.134, IF 0.47375, lang 0.24353, math 0.05, reasoning 0).
  - 9B `results/baseline_9b.json`: MMLU **0.59**, LB **0.15027** (coding 0, data 0.10333, IF 0.45583, lang 0.22401, math 0.05, reasoning 0).
- Tier-1 (2,000 MMLU-Pro + 200 stratified LiveBench; 4B batch 8 both, 9B batch 4 both; computed by `scripts/run_tier_baseline.py` with MMLU and LB on separate GPUs):
  - 4B `results/baseline_4b_tier1.json`:
    - MMLU **0.4725** (945/2000; `mmlu_only`/`tier1` pass limit **0.448875** = ≥898/2000, at most 47 lost).
    - LB overall **0.23746** (floor 0.13746), coding **0.22222** n=18 (floor 0.12222), data_analysis **0.2575** n=20 (floor 0.1575), IF **0.52880** n=57 (floor 0.39660), language **0.21923** n=26 (floor 0.11923), math **0.04808** n=52 (floor <0 → passes), reasoning **0.0** n=27 (passes).
  - 9B `results/baseline_9b_tier1.json`:
    - MMLU **0.515** (1030/2000; pass limit **0.48925** = ≥979/2000).
    - LB overall **0.23256** (floor 0.13256), coding **0.16667** (floor 0.06667), data_analysis **0.3365** (floor 0.2365), IF **0.51345** (floor 0.38509), language **0.17367** (floor 0.07367), math **0.03846** (floor <0), reasoning **0.03704** (floor <0).
  - Always match baseline batch size when comparing (`--batch-size 8` for 4B, `--batch-size 4` for 9B).
- Pool limits: MMLU-Pro test = **12,032**; LiveBench = **1,436 unique questions** (IF 400, math 368, reasoning 200, lang 190, data 150, coding 128). Full LB on 2 GPUs ≈ 26 min (4B) / 42 min (9B).

## 4. Calibration data hygiene
- `data/calib_heldout.pt` = int64 `(1269, 256)` = 324,864 tokens (chat-templated user turns from MMLU-Pro and LiveBench **excluding quick-100 AND tier-2000/200 by both question_id and question text**, EOS per prompt, packed slices, seed 1234).
- Built by `scripts/build_calibration.py` (manifest `data/CALIBRATION.json`). Strictly disjoint from all current eval splits; keep disjoint from any future final splits (regenerate exclusions if new eval files are drawn from pool).

## 5. Lattice code & GPTQ method (implemented and verified)
- **Lattice (blog Step 9):** `z ∈ Z^16` with `||z||₂² ≤ 280` → exact count `9,019,406,024,611,131,553 < 2^63`. One `int64` integer per 16 weights = **8 bytes/16 weights = 4.0 bits/weight**. Per blog: **one scale shared by the whole output row** (`scales` fp16 `(out_f,)`).
- **Step 11 residual:** optional 2nd integer vector at `s2 = s1 / scale2_div` (default `8.0`). 1-code = 1 int64/16w (~4 bits/weight); 2-code = 2 int64/16w (~8 bits/weight). Gaussian `rel_frob`: 1-code ~9.35%, 2-code `s1/8` ~1.96%.
- **Modules (`harness/interventions.py`):**
  - `LatticeLinear` (`kind="lattice"`): buffers `codes` int64 `(out_f, in_f/16)`, `scales` fp16 `(out_f,)`, optional `codes2` int64. `dense_weight()` unrank-decodes and caches dense bf16 in `self._cache` during inference (`not torch.is_grad_enabled()`). `storage_stats()` counts codes + scales (+bias) in `stored_params`/`stored_bytes`, never `_cache`. `_non_owning_shared=True` (via `share_storage_from`) excludes shared buffers from aggregate accounting.
  - `LatticeEmbedding` (`kind="lattice_embedding"`): `forward` unrank-decodes only unique token IDs in the batch — **never materializes/caches the full table in HBM**.
  - `GroupInt4Linear` (`kind="int4_group_packed"`): two 4-bit weights per uint8 + fp16 group scales (comparison).
- **GPTQ (`harness/lattice.py`, `harness/gptq.py`):**
  - `compute_cholesky_hinv(H_cpu, dev, damp_pct=0.05)` → `C = cholesky(Hinv, upper=True)` in float64 with retry/damping (`Cᵀ C = Hinv`). Do NOT use `Hinv` row ratios or `C = Linv.T`.
  - `encode_gptq_lattice_groups`: **joint per 16-group quantization on fully compensated weights**. Inside superblocks `bs=128`, for group `[c0,c1)` compute `wg = Wm[:, c0:c1] - Err_blk[:, :c0-i1] @ C[i1:c0, c0:c1]`, `z1 = nearest_in_ball(wg/s1)` (joint 16-vector, NOT per-column budget reserve), `q = s1*z1 (+ s2*z2)`, `Err_loc = (wg - q) @ Cinv[c0:c1, c0:c1]`, propagate after superblock `Wm[:, i2:] -= Err_blk @ C[i1:i2, i2:]`. Verified identical to sequential per-column GPTQ (`6.9e-18` max diff given same `Q`).
  - `_nib_core` / `_rank_core`: static-shape sync-free nearest-in-ball (`||z||² ≤ 280` guaranteed via radial init + 16 masked reduction steps + exact suffix-drop fallback + 2 refinement sweeps) and exact rank, wrapped in lazy cached `torch.compile(fullgraph=True, dynamic=False)` (one-time ~30s compile per row-count shape, then ~0.4ms/group; disk cache shared across processes). Same output quality to 4 decimals as uncompiled `nearest_in_ball`.
  - `collect_hessians`: accumulates on GPU in module chunks bounded by `gpu_budget_gb=2.5` using `addmm(..., out=...)`, copies to CPU once per chunk (200 text linears × 98,304 tokens in ~209s, 16.05GB peak VRAM). Also collects `lm_head` Hessian from `last_hidden_state` when requested. Modules with `tok_counts < max(1024, in_f/2)` (e.g. visual linears on text calibration) automatically fall back to RTN (`visual_residual` default True).
- **Layer-level results (4B held-out `out_rel_err`):**
  - GPTQ lattice 1-code (`t=210, damp=0.05`): **0.043–0.095** (`in_proj_qkv` 0.045, `gate` 0.066, `down` 0.081–0.095, `up` 0.094, `q_proj` 0.067).
  - GPTQ lattice 2-code (`s1/8`): **0.024–0.050** (`in_proj_qkv` 0.028, `gate` 0.024, `down` 0.042–0.050, `up` 0.031, `q_proj` 0.040) — beats int4 GPTQ (`g128`: 0.031/0.064/0.080–0.091/0.084/0.021) on MLPs with far lower weight error.
  - RTN 1-code `out_rel_err` 0.095–0.117 (worse than GPTQ lattice 1-code).

## 6. Stages, save/reload and accounting
- `STAGE_REGISTRY` keys added in `harness/stages.py`: `lattice` / `quant_lattice` → `stage_lattice`; `quant_gptq` / `quant_gptq_int4` → `stage_quant_gptq`.
- `stage_lattice` config highlights:
  - `method` (`gptq`|`rtn`), `residual` (bool default), `residual_patterns` (regex list/str), `one_code_patterns`, `residual_layers`, `one_code_layers` (later/explicit 1-code overrides win).
  - `target_norm2` (default 210), `scale2_div` (8.0), `damp_pct` (0.05), `max_calib_tokens` (98304), `min_dim` (256 — skips tiny `in_proj_a/b` with out=32).
  - `include_embed_tokens` (RTN `LatticeEmbedding`, `embed_residual`, `embed_target_norm2`), `include_lm_head` (`lm_head_residual`, `lm_head_method`), `share_embed_lm_head` (default True when both & tied: `lm_head` is a non-owning `LatticeLinear` sharing `embed_tokens` codes via `share_storage_from`).
  - `include_visual` (False default; when True encoded via RTN since visual never runs on text calibration), `visual_residual` (True default; set False for 1-code visual).
- `parse_stage_spec` syntax: `lattice:method=gptq,residual=false,residual_patterns=down_proj,include_embed_tokens=true,...` (avoid commas in regex unless inside JSON `[...]`).
- `harness/pipeline.py` save/reload handles all new kinds and `shared_from` re-linking. Verified on tiny model: `account_model` `stored_bytes`/`stored_params` identical before/after reload and `maxdiff = 0.0` logits (note: construct test models casting only parameters, not `.to(dtype)` which casts `rotary_emb.inv_freq` buffers!).
  - After replacing `embed_tokens`/`lm_head` with custom modules, **do NOT call `model.tie_weights()`** (looks up `.weight` parameter).
- **Accounting convention (matches blog footnote 1: code integers counted as parameters, including 64-bit ints; bytes = actual stored bytes):**
  - `stored_params` = non-owning code integers + scales + uncompressed generic params (norms, small linears like `in_proj_a/b`, etc.); non-owning shared `lm_head` excluded so tied codes are counted once.
  - `stored_bytes` = actual bytes of those stored tensors. **`dense_weight()` inference caches (dense bf16 weights kept in HBM for fast GEMM) are runtime cache memory, NOT counted in `stored_bytes`/`stored_params`.** Always distinguish **stored checkpoint size / stored HBM for codes** from **runtime VRAM with decoded caches** (and peak eval VRAM) in reports. `LatticeEmbedding` is the exception: its full table is never cached.

## 7. Evaluation & search entry points
- In-memory candidate eval (fast, no checkpoint): `scripts/search_candidates.py`
  - `--stages ... --baseline-json results/baseline_4b_tier1.json --guardrail-tier mmlu_only|tier1 --benchmarks mmlu_pro[,livebench] --mmlu-file mmlu_pro_2000.jsonl --livebench-file livebench_200.jsonl --batch-size 8 --calib-batches 64 --calib-batch-size 8`
  - Parallel on 2 GPUs: run two processes with `CUDA_VISIBLE_DEVICES=0` / `1` (each uses `--device cuda:0`). Always use absolute paths or `cd` inside each subshell (beware `A && B & C &` precedence).
- Checkpointed eval (final verification through reload): save via `save_compressed_checkpoint(model, dir)` then `python -m harness.eval_compressed --checkpoint <dir> --model-dir models/Qwen3.5-4B --baseline-json <base.json> --guardrail --guardrail-tier strict --mmlu-file ... --livebench-file ... --batch-size 8 --output <eval.json>` (see `harness/eval_compressed.py --help` for exact flag names).
- Tier baselines: `python scripts/run_tier_baseline.py --model ... --mmlu-file ... --livebench-file ... --batch-size 8` (4B; 4 for 9B). Use `strict` baseline splits disjoint from calibration before final `strict` claims.

## 8. Dead ends (do not retry)
- Per-column budget-reserve lattice GPTQ (`encode_gptq_lattice` old version) — starved late group coords, `w_rel` 0.23–0.38 and worsened `out_rel_err` to 0.16–0.21.
- Unpatched greedy-only `nearest_in_ball` (left out-of-ball vectors → code corruption); `lattice_rank` now asserts bound.
- `C = Linv.T` as GPTQ update matrix; `E H[:, m:] = 0` as an invariant on `W - Q` (false once tail columns are rounded).
- Simultaneous 16-col `E_scaled` GPTQ cross-updates; Hessians with `< in_features` tokens; damp_pct=0.01 non-PD on layer 0 (use 0.05 default for lattice); `model.get_base_model()` (absent — use `model.model`); `model.tie_weights()` after module replacement; `distill` lr=1e-4 (collapsed MMLU).
- Old pre-fix results (`results/control_4b_identity.json`, `results/search_4b_*.json`, `results/archive_reports/`) are invalid for guardrail comparisons.

## 9. Current progress snapshot
- Git commits: `2ea3e35` (initial harness/tiers/guardrails/baselines/docs), `2eb56a1` (lattice modules, packed int4, GPTQ drivers, tier-1 baselines), `bc366c1` (joint-group lattice GPTQ, stage_lattice/stage_quant_gptq, fast compiled cores, tests — 18 unit + 8 scoring tests passing), `1d04adc` (chunked GPU Hessian accumulation), plus handover updates.
- In flight: Round 1 4B candidates (`mmlu_only` on `mmlu_pro_2000.jsonl`, threshold ≥0.448875):
  - `r1_4b_lat1c_all` (GPU 0): 1-code GPTQ lattice on all text linears + 1-code RTN embed (shared `lm_head`) + 1-code RTN visual (~4.2 bits/orig param blog-like).
  - `r1_4b_lat_down2c_emb2c` (GPU 1): `down_proj` 2-code GPTQ lattice, other text linears 1-code GPTQ, embed 2-code RTN (shared `lm_head`), visual 1-code RTN.
