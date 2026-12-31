# Handover — Qwen3.5 Mechanistic Compression Project (updated 2026-12-31 00:28 UTC)

## Read first: governing rules & environment
- **Goal**: Validate mechanistic/targeted compression (`docs/compression.md`, `/workspace/PROGRESS.md`) on **Qwen3.5-4B** then **Qwen3.5-9B** on **MMLU-Pro** and **LiveBench**, keeping final evaluation within **5% relative drop** on MMLU-Pro and every LiveBench category (`strict` tier).
- **HF token**: `/root/.hf_token`. **NEVER print token value or write it into files/logs.** Use `export HF_TOKEN="$(cat /root/.hf_token)"`, `HF_HOME=/workspace/qwen_compression/models/.hf_home`.
- **Python & packages**: `/venv/main/bin/python` (Python 3.12, `torch 2.14.1+cu132`, `transformers 5.27.1`, `triton 3.8.0`, **`flash-linear-attention 0.6.2`**, **`fla-core 0.6.2`**, `einops`). Note: `fla` Triton kernels are now installed and active for GatedDeltaNet (`chunk_gated_delta_rule` / `fused_recurrent_gated_delta_rule`); `causal_conv1d` external wheel is not installed, but `scripts/fast_eval_thinking.py` uses `fla.modules.causal_conv1d.ops.causal_conv1d_update` natively.
- **Hardware**: 2× RTX 3090 (24 GB each), 64 GB overlay disk (~33 GB free).
- **Git**: `/workspace/qwen_compression` on branch `main`, remote `origin = git@github.com:lewisvic/llm_compression.git`. **Commit regularly at milestones; NEVER run `git push`** (owner pushes externally).

---

## 1. Major Breakthrough: Thinking-Mode Evaluation & Fast Engine
All evaluations prior to `2026-12-30 22:23` used `enable_thinking=False`, greedy decoding, and short caps (`32`/`256`), severely skewing results (`47.25%` 4B MMLU-Pro, `0.0%` LiveBench reasoning, `4.8%` LiveBench math vs. Qwen3.5's official thinking-mode `79.1%` 4B / `82.5%` 9B MMLU-Pro).

### Fast Thinking-Mode Engine (`scripts/fast_eval_thinking.py`)
Stock HF `model.generate()` with `fla` was CPU launch-bound at `40–46 ms/step` (`346 tok/s` at B=16) and hit `DynamicCache` fragmentation OOMs on long thinking chains.
`FastQwen35Engine` in `scripts/fast_eval_thinking.py` solves this while remaining **compatible with custom compressed modules (`LatticeLinear`, `LatticeEmbedding`, `GroupInt8Linear`, `VQLinear`)**:
- Fused `fla 0.6.2` Triton ops (`causal_conv1d_update`, in-place `fused_recurrent_gated_delta_rule_fwd`, `rms_norm_gated`).
- Custom Triton kernels: `triton_rmsnorm_zero_centered`, `triton_fused_rope_kv_write`, `triton_paged_flash_decode` (2-stage split-KV FlashDecoding, 4.3× faster than masked SDPA at L=8192).
- Block-paged KV cache (auto-sized to free VRAM) + single `torch.cuda.CUDAGraph` for all 32 layers + **continuous batching** (refills freed slots immediately on EOS `248046`/`248044`).
- GPU-native official Qwen3.5 thinking sampling: `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5` (`(B, V)` bool mask), official MC prompt (`Please show your choice in the \`answer\` field with only the choice letter, e.g., "answer": "C".`), `extract_choice_letter_thinking` (handles Qwen omitting leading quote `answer": "C"`).
- **Verified**: `100% top1_match` vs stock HF across 256 teacher-forced decode steps crossing 4 KV block boundaries; pure decode up to **2,469 tok/s at B=64** (**7.1×** over stock HF); sustained **914–1,318 tok/s** on 100-question thinking evals (`max_new=16384`, `B=32`, `21.8 GB` peak VRAM, zero OOMs).

### Qwen3.5-4B Thinking-Mode Baseline (`results/baseline_4b_thinking_100.json`)
Official thinking protocol (`mmlu_pro_100.jsonl` + `livebench_100.jsonl`, `B=32`, `max_new=16384`, `seed=42`, 27m15s total on 1× 3090):

| Metric | Old Non-Thinking (`baseline_4b`) | **Thinking Mode (`baseline_4b_thinking_100`)** | Notes |
|---|---:|---:|---|
| **MMLU-Pro-100** | 0.5500 *(tier1: 0.4725)* | **0.7200** | 92% `</think>` closure, med 5,234 tok, 709.5s |
| **LiveBench-100 Overall** | 0.1614 *(tier1: 0.2375)* | **0.5700** | 76% `</think>` closure, med 6,804 tok, 899.4s |
| — `reasoning` (n=20) | 0.0000 | **0.7000** | `web_of_lies_v2`: **1.00**, `zebra_puzzle`: **1.00**, `spatial`: 0.143 |
| — `math` (n=20) | 0.0481 | **0.5500** | `AMPS_Hard`: **0.857**, `math_comp`: 0.571, `olympiad`: 0.167 |
| — `instruction_following` (n=20) | 0.5288 | **0.8667** | `story_generation`: **1.00**, `simplify`/`summarize`: 0.867 |
| — `language` (n=15) | 0.2192 | **0.4934** | `connections`: 0.550, `plot_unscrambling`: 0.530, `typos`: 0.400 |
| — `coding` (n=10) | 0.2222 | **0.3000** | `LCB_generation`: **0.600**; **`coding_completion`: 0.000 (scorer bug — see below)** |
| — `data_analysis` (n=15) | 0.2575 | **0.2847** | `tablejoin`: 0.454, `tablereformat`: 0.400; **`cta`: 0.000 (scorer issue — see below)** |

*(Sanity check on first 32 MMLU items `results/mmlu_pro_32_thinking_fast.json`: 25/32 = **78.125%** after quote-parser fix, matching official 79.1%.)*

**Two LiveBench scorer bugs spotted in `scripts/eval_benchmarks.py` (fixable offline on saved responses!):**
1. `coding/coding_completion`: `score_coding` runs extracted body snippet directly without prepending the prompt's `partial_solution` function header → `IndentationError` on valid completions.
2. `data_analysis/cta`: model outputs clean column-type strings (`total_est__fee`, `id`, etc.) yet `livebench_v1_official` returns `0.0` (`official_status: None`) — inspect expected `row` schema / answer formatting.

---

## 2. First Thinking-Mode Compression Result (PASS!)
Candidate runner: `scripts/eval_thinking_candidate.py`.
**`results/candidates/think_4b_t2c_e1c_v1c.json`** (checkpoint saved at **`results/ckpt_4b_t2c_e1c_v1c`**):
- **Stages**: All text linears 2-code GPTQ (`sequential=True, refit_scale_h=True`), tied `embed_tokens`/`lm_head` 1-code RTN shared, visual linears 1-code RTN (`max_calib_tokens=65536`, no recovery stage yet).
- **MMLU-Pro-100 Thinking**: **0.7300 vs 0.7200 baseline (+1.39% rel, `PASS`!)**, `</think>` closure **93%**, shorter median thinking (**4,237** vs 5,234 tok).
- **Honest Storage Accounting**:
  - **Stored bytes**: `9.079 GB → 4.110 GB` (**2.21× smaller**, `54.7%` reduction, `7.24` effective bits/orig param; will drop ~40 MB further now that `merger.linear_fc[12]` is fixed).
  - **Stored params**: `4.539B → 0.542B` (**8.37× fewer**, `88.1%` reduction).
- **Key takeaway**: Under non-thinking (`enable_thinking=False`), compressing *only* MLP to 2c failed (`0.462 vs 0.504`, −8.3% rel). Under thinking mode, compressing the **entire model** (all text 2c + embed 1c + visual 1c) actually **exceeded** baseline (+1.0 pp) without even running `stage_recover`! This opens huge room to push toward **3×–4× byte compression (4.0–5.5 bpp) and 12×–15× param reduction**.

---

## 3. Architecture Breakdown & Per-Layer Sensitivity Map

### Loaded Parameter & Byte Budgets (exact from `config.json` & safetensors)
- **Qwen3.5-4B** (`4,539.27M` params, `9.079 GB` bf16):
  - `mlp` (96 linears): `2,264.92M` (**49.9%**, 4.530 GB)
  - `linear_attn` (72 large + 48 small + 24 conv): `1,011.35M` (**22.3%**, 2.023 GB)
  - `self_attn` (32 linears): `293.60M` (**6.5%**, 0.587 GB)
  - `embed_tokens` (**tied** w/ `lm_head`): `635.70M` (**14.0%**, 1.271 GB)
  - `visual` (incl. `merger` 27.3M): `333.51M` (**7.3%**, 0.667 GB)
- **Qwen3.5-9B** (`9,409.81M` params, `18.820 GB` bf16):
  - `mlp`: `4,831.84M` (**51.3%**, 9.664 GB)
  - `linear_attn`: `1,617.69M` (**17.2%**, 3.235 GB)
  - `self_attn`: `469.76M` (**5.0%**, 0.940 GB)
  - **`embed_tokens` + `lm_head` (UNTIED!)**: `1,017.12M` + `1,017.12M` = **21.6%** (4.068 GB total — must handle separately!)
  - `visual` (incl. `merger` 40.1M): `456.01M` (**4.8%**, 0.912 GB)

### 4B Sensitivity Sweep (`scripts/profile_sensitivity_and_recover.py`, `results/layer_sensitivity_4b.json`)
- Early layers and `embed_tokens` dominate quantization KL:
  - `embed_tokens`: 1c KL `0.1416` → 2c `0.0727`
  - Layer 0 (`linear_attn`): `mlp_1c` KL `0.0447` → `0.0199`; `attn_1c` KL `0.0541` → `0.0270`
  - Layer 3 (`self_attn`): `attn_1c` KL **`0.1201`** → `0.0763`; Layer 7 (`self_attn`): `attn_1c` KL `0.0639`; Layer 19 (`self_attn`): `0.0458`
  - Middle/late layers (11–31): most MLPs & attns have 1c KL `0.002–0.008` (10×–20× less sensitive!).
- Full-model 8k held-out validation Pareto curve (`visual=1c_rtn` base, `results/layer_sensitivity_4b.json`):
  - `all_1c_text_and_embed` (**4.10 bpp**, 3.90× smaller, 0 2c mods): KL `0.3828`, agree `78.8%`
  - `heuristic_down2c_emb2c` (5.33 bpp, 3.00× smaller, 33 2c mods): KL `0.3511`, agree `80.4%`
  - **`kl_block` @ 4.50 bpp** (**3.56× smaller**, 30 2c mods): KL **`0.3418`**, agree `79.9%` *(beats heuristic at 0.83 bpp less!)*
  - **`kl_block` @ 5.00 bpp** (**3.20× smaller**, 65 2c mods): KL **`0.3114`**, agree `80.6%`
  - **`kl_block` @ 5.49 bpp** (**2.92× smaller**, 96 2c mods): KL **`0.2966`**, agree `80.9%`
  - **`kl_block` @ 5.98 bpp** (**2.68× smaller**, 90 2c mods + embed 2c): KL **`0.2767`**, agree `82.4%` *(closes 80% of 1c→2c KL gap!)*
  - `all_2c_text_and_embed` (**7.80 bpp**, 2.05× smaller, 201 2c mods): KL `0.2503`, agree `84.1%`
- **Outlier clipping (`scale2_div`)**: ~13–14% of 16-groups clip near `||z1||^2 >= 270`; lowering `scale2_div` from `8.0 → 4.0` improves 2c Hessian output L2 across **all** tested modules (`L15.down`: `0.0526→0.0467`, `L27.down`: `0.2448→0.2336`, `L3.q_proj`: `0.0169→0.0117`). Test `scale2_div=4.0` next!
- **30-step `stage_recover` proof (96 MLP modules, ~23s steady-state @ 0.76s/step, 14.75 GB peak VRAM)**: properly scaled (`lr_scales=3e-6` additive ≈ `1e-3` multiplicative in new `alpha` parameterization), **1c-MLP KL drops `0.2139 → 0.1635` (+23.6% recovery, agree `0.869 → 0.889`)** and **2c-MLP KL drops `0.1342 → 0.1093` (+18.5% recovery, agree `0.908 → 0.923`)** with **zero extra bytes**.

---

## 4. Harness Fixes Applied (`harness/interventions.py`, `harness/stages.py`, `harness/pipeline.py`)
1. **Fixed `stage_recover` explosion, speed, VRAM, and bugs (`harness/interventions.py`)**:
   - **Multiplicative scale parameterization**: lattice row scales are `~0.005`, so old raw additive `lr_scales=3e-4` caused ±6% jumps/step and exploded (`KL 0.22 → 1.20`). Replaced with `s = s_init * alpha` (`alpha` initialized to `1.0`, `lr_scales=1e-3`, warmup + cosine decay).
   - **Eliminated `dW` GEMM & fp32 weight temporaries in `_LatticeRowScaleLinearFn`**: since `|8 z1 + z2| <= 144 <= 256`, `Q` is **100% bit-exact in `bfloat16`**. Forward computes `y_u = F.linear(x, Q_bf16); y = y_u * s_f`; backward computes `grad_x = (grad_out * s_f) @ Q_bf16` and `grad_s = (grad_out * y_u).sum(0) / sd`.
   - **Fixed silent bf16 RMSNorm underflow**: text 1D RMSNorms now train via fp32 master parameters (visual norms excluded).
   - **Fixed tied `lm_head` corruption**: skips `_non_owning_shared` modules during recovery.
   - **Eliminated 3.5 GB logits OOM**: `recover_lattice_scales` now calls `text_model` directly and runs `lm_head` + fp32 `log_softmax` + KL/CE in **checkpointed 128-token chunks** (~130 MB vs 3.5 GB peak).
2. **`harness/stages.py`**:
   - Fixed visual default patterns to `r"(mlp|merger)\.linear_fc[12]$"` (captures `merger.linear_fc{1,2}`).
   - Added `residual_modules` / `one_code_modules` exact module-name list overrides to `stage_lattice` (directly accepts Pareto allocations from sensitivity profiling).
   - Rounded `stage_prune_mlp`'s `new_inter` to a multiple of `align_multiple=16` so downstream `stage_lattice` on `down_proj` never silently skips pruned layers.
3. **`harness/pipeline.py`**: populated `context["recovery_teacher"]` inside `run_compression_core`.

---

## 5. Exact Next Steps When Resuming
1. **Evaluate saved checkpoint `results/ckpt_4b_t2c_e1c_v1c` on `livebench_100.jsonl`** (~12 min on GPU 0) to confirm it passes LiveBench too:
   ```bash
   CUDA_VISIBLE_DEVICES=0 /venv/main/bin/python -u scripts/fast_eval_thinking.py \
     --model models/Qwen3.5-4B --checkpoint results/ckpt_4b_t2c_e1c_v1c \
     --benchmarks livebench --livebench-file livebench_100.jsonl \
     --batch-size 32 --max-new-tokens 16384 --device cuda:0 --seed 42 \
     --output results/candidates/think_4b_t2c_e1c_v1c_lb.json
   ```
2. **Fix the two LiveBench scorers** (`coding_completion` prepending `partial_solution`; `data_analysis/cta` schema) in `scripts/eval_benchmarks.py` and re-score `results/baseline_4b_thinking_100.json` offline.
3. **Push 4B to 3×–4× byte reduction (4.0–5.5 bpp) & 12×–15× param reduction**:
   - Run **all-1c** (`~2.29 GB`, 3.97× smaller, 15.5× fewer params) AND **sensitivity-guided `kl_block` 5.0 bpp / 5.5 bpp** (using `residual_modules` from `results/layer_sensitivity_4b.json`) WITH the newly fixed multiplicative `stage_recover` (and test combining `prune_mlp` 10–20% + lattice + `recover`!).
   - Build a **leak-free thinking-mode calibration tensor** (`data/calib_thinking_4b.pt`) by generating teacher `<think>...</think>` rollouts on prompts drawn strictly from the untouched disjoint pool (9,848 MMLU + 1,136 LiveBench excluding `mmlu_pro_{100,2000}` and `livebench_{100,200}`) so GPTQ Hessians and `stage_recover` targets match the thinking distribution (currently `calib_heldout.pt` has only non-thinking prompts!).
4. **Validate on Qwen3.5-9B**:
   - Run 9B thinking baseline on `mmlu_pro_100.jsonl` + `livebench_100.jsonl` via `scripts/fast_eval_thinking.py` (bf16 weights ~18.8 GB on a 24 GB 3090 → use `--batch-size 12` or `16`; `FastQwen35Engine` auto-sizes the KV block pool).
   - Apply the validated 4B compression + recovery recipe to 9B (remembering 9B's **untied** `embed_tokens` + `lm_head`: test `embed_residual=False, lm_head_residual=False` vs `lm_head_residual=True`).
5. **Final `strict` evaluation**: Run final selected 4B & 9B checkpoints (via `--checkpoint` reload!) on larger disjoint splits (`mmlu_pro_500` / `mmlu_pro_2000` + `livebench_200`, sharded across both 3090s) enforcing `strict` ≤5% relative drop on every metric.

---

## 6. Dead Ends (do NOT retry)
- Non-thinking evaluation (`enable_thinking=False`) or greedy thinking decoding (causes repetition loops).
- Raw additive `lr_scales >= 1e-4` on lattice scales (causes explosion; use multiplicative `alpha` now in `recover_lattice_scales`).
- `DynamicCache` + synchronous batching in HF `generate()` for thinking eval (46 ms/step CPU launch bound + allocator OOM retries; always use `scripts/fast_eval_thinking.py`).
- Passing `attn_mask` to PyTorch SDPA on static caches (disables FlashAttention, 4.3× slower).
- Per-column budget-reserve lattice GPTQ (`encode_gptq_lattice`), wrong Cholesky factorizations (`C = Linv.T`), `torch.compile(..., dynamic=True)` in lattice encoder loop, CUPTI profiler with CUDA graphs, `model.to(dtype=...)` on reload (casts fp32 RoPE `inv_freq`), `model.tie_weights()` after replacing embeddings.
- Pre-fix loader artifacts (`results/search_4b_*`, `results/control_4b_identity.json`) and pre-thinking baselines (`results/baseline_*` without `_thinking_`) for compression decisions.
