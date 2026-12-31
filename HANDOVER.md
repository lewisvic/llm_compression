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
| **LiveBench-100 Overall** | 0.1614 *(tier1: 0.2375)* | **0.5900** | 76% `</think>` closure, med 6,804 tok, 899.4s *(re-scored after `coding_completion` fix)* |
| — `reasoning` (n=20) | 0.0000 | **0.7000** | `web_of_lies_v2`: **1.00**, `zebra_puzzle`: **1.00**, `spatial`: 0.143 |
| — `math` (n=20) | 0.0481 | **0.5500** | `AMPS_Hard`: **0.857**, `math_comp`: 0.571, `olympiad`: 0.167 |
| — `instruction_following` (n=20) | 0.5288 | **0.8667** | `story_generation`: **1.00**, `simplify`/`summarize`: 0.867 |
| — `language` (n=15) | 0.2192 | **0.4934** | `connections`: 0.550, `plot_unscrambling`: 0.530, `typos`: 0.400 |
| — `coding` (n=10) | 0.2222 | **0.5000** | `LCB_generation`: **0.600**, `coding_completion`: **0.400** *(fixed in `eval_benchmarks.py`!)* |
| — `data_analysis` (n=15) | 0.2575 | **0.2847** | `tablejoin`: 0.454, `tablereformat`: 0.400, `cta`: 0.000 *(verified genuine 0/5, no scorer bug)* |

*(Sanity check on first 32 MMLU items `results/mmlu_pro_32_thinking_fast.json`: 25/32 = **78.125%** after quote-parser fix, matching official 79.1%.)*

**LiveBench scorer audit (COMPLETED):**
- Fixed `coding/coding_completion` in `scripts/eval_benchmarks.py` (prepending `partial_solution`, preserving leading indentation in `_strip_think_preserve_indent`, and adding LiveCodeBench standard functional imports). Verified 9/9 test groups pass in `scripts/test_eval_scoring.py`, and re-scored `results/baseline_4b_thinking_100.json` offline (`scripts/rescore_livebench.py`): `coding 0.30 → 0.50`, overall `livebench 0.5700 → 0.5900`.
- Verified `data_analysis/cta` has NO scorer bug (all 5 closed cleanly and picked wrong column class).

---

## 2. First Thinking-Mode Compression Result (MMLU PASS, LiveBench Diagnostic!)
Candidate runner: `scripts/eval_thinking_candidate.py` & dual-GPU shard runner `scripts/run_dual_gpu_eval.py`.
**`results/candidates/think_4b_t2c_e1c_v1c.json`** + **`results/candidates/think_4b_t2c_e1c_v1c_lb.json`** (checkpoint saved at **`results/ckpt_4b_t2c_e1c_v1c`**):
- **Stages**: All text linears 2-code GPTQ (`sequential=True, refit_scale_h=True`, `scale2_div=8.0`), tied `embed_tokens`/`lm_head` **1-code RTN shared**, visual linears 1-code RTN (`max_calib_tokens=65536`, **no `stage_recover` yet**).
- **Honest Storage Accounting**:
  - **Stored bytes**: `9.079 GB → 4.110 GB` (**2.21× smaller**, `54.7%` reduction, `7.24` effective bits/orig param; drops ~40 MB further with fixed `merger` pattern).
  - **Stored params**: `4.539B → 0.542B` (**8.37× fewer**, `88.1%` reduction).
- **Full Thinking-Mode Scores (baseline → compressed, reload-verified via `--checkpoint`)**:
  - **MMLU-Pro-100**: `0.7200 →` **`0.7300` (+1.39% rel, PASS!)**, `</think>` closure 93%
  - **LiveBench-100 Overall**: `0.5900 →` **`0.4861`** (−17.61% rel, FAIL strict; `</think>` closure 69% vs 76%, med tok 8,742 vs 6,804, dual-GPU wall time 13.2m @ 1,241 agg tok/s)
    - `coding`: `0.5000 →` **`0.5000` (+0.00%, PASS!)**
    - `instruction_following`: `0.8667 →` **`0.8262` (−4.66%, PASS!)**
    - `math`: `0.5500 → 0.5000` (−9.09%, 1 Q short of strict pass)
    - `reasoning`: `0.7000 → 0.6000` (−14.29%, 2 Q short of strict pass)
    - `data_analysis`: `0.2847 → 0.1620` (−43.09%)
    - **`language`: `0.4934 → 0.1773` (−64.06% — dominant failure!)**
- **Mechanistic Diagnosis**:
  1. Under thinking mode, MMLU-Pro (+1.4%), coding (0.0%), and instruction following (−4.7%) ALL pass even with zero recovery — whereas non-thinking MMLU failed at −8.3% on MLP 2c alone.
  2. **`language` (`connections`, `plot_unscrambling`, `typos`) collapsed by −64%**, directly matching our GPU 1 sensitivity finding that **1-code RTN `embed_tokens`/`lm_head` is the #1 single largest KL source in the entire model** (`1c KL=0.0988`, `lm_head_h_l2=0.1658`) — rare-token lexical/typo tasks depend heavily on embedding/unembedding fidelity!
  3. **Actionable hypothesis for next run**: Keep `embed_tokens`/`lm_head` at **2-code** (or bf16/GPTQ), compress insensitive middle/late layers L11–L30 to **1-code** via `kl_block` (`~5.5–6.0 bpp`, 2.7×–3.0× smaller!), use `scale2_div=4.0`, and apply our now-fast multiplicative `stage_recover`!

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
   - **Eliminated 3.5 GB logits OOM & 50× frozen-`lm_head` re-decode slowdown**: `recover_lattice_scales` calls `text_model` directly and runs `lm_head` + fp32 `log_softmax` + KL/CE in **checkpointed 128-token chunks** (~130 MB vs 3.5 GB peak), AND `LatticeLinear.dense_weight()` now caches weights whenever `not (torch.is_grad_enabled() and self.scales.requires_grad)` (fixing frozen `lm_head` re-decoding 635M weights 16×/step) and skips unused `visual` modules during recovery.
2. **`harness/stages.py`**:
   - Fixed visual default patterns to `r"(mlp|merger)\.linear_fc[12]$"` (captures `merger.linear_fc{1,2}`).
   - Added `residual_modules` / `one_code_modules` exact module-name list overrides to `stage_lattice` (directly accepts Pareto allocations from sensitivity profiling).
   - Rounded `stage_prune_mlp`'s `new_inter` to a multiple of `align_multiple=16` so downstream `stage_lattice` on `down_proj` never silently skips pruned layers.
3. **`harness/pipeline.py`**: populated `context["recovery_teacher"]` inside `run_compression_core`.

---

## 5. Exact Next Steps When Resuming
1. **Test the `embed_tokens` 2c + `kl_block` 5.5–6.0 bpp + `scale2_div=4.0` + fast multiplicative `stage_recover` hypothesis on 4B**:
   - Directly test whether upgrading `embed_tokens`/`lm_head` from 1c → 2c (with `kl_block` 6.0 bpp: 90 sensitive early/attn modules + `embed_tokens` at 2c, remaining 110 text + 98 visual modules at 1c → **2.68× smaller, ~10× fewer params**) + `scale2_div=4.0` + 120-step multiplicative `stage_recover` (~1.5 min!) fixes the LiveBench `language` (−64%) / `data_analysis` (−43%) drop and passes **all** LiveBench categories + MMLU-Pro!
   - Also compare `embed_tokens` left bf16 (only +1.27 GB) vs 2c RTN vs 2c GPTQ on `lm_head` to isolate whether `language` needs 2c or bf16 embeddings.
   - Use `scripts/run_dual_gpu_eval.py` for 2× faster LiveBench-100 / MMLU-100 evals across both 3090s (~10–13 min per 100-item LiveBench run).
2. **Push 4B further (3×–4× byte reduction / 12×–15× param reduction)**:
   - Test `kl_block` 5.0 bpp (`3.20×` smaller) and `all-1c` (`3.97×` smaller) + `stage_recover` + optional `prune_mlp` (10–20%, `align_multiple=16`).
   - Build a **leak-free thinking-mode calibration tensor** (`data/calib_thinking_4b.pt`) by generating teacher `<think>...</think>` rollouts on prompts drawn strictly from the untouched disjoint pool (9,848 MMLU + 1,136 LiveBench excluding `mmlu_pro_{100,2000}` and `livebench_{100,200}`) so GPTQ Hessians and `stage_recover` targets match the thinking distribution (currently `calib_heldout.pt` has only non-thinking prompts!).
3. **Validate on Qwen3.5-9B**:
   - Run 9B thinking baseline (`results/baseline_9b_thinking_100.json`) via `scripts/run_dual_gpu_eval.py` (use `--batch-size 12` or `16` since 9B bf16 is 18.8 GB on a 24 GB 3090).
   - Apply the validated 4B recipe to 9B (remembering 9B's **untied** `embed_tokens` + `lm_head`: 2c on both or 1c `embed` + 2c `lm_head`).
4. **Final `strict` evaluation**: Run final selected 4B & 9B checkpoints (via `--checkpoint` reload!) on larger disjoint splits (`mmlu_pro_500` / `mmlu_pro_2000` + `livebench_200`, sharded across both 3090s) enforcing `strict` ≤5% relative drop on every metric.

---

## 6. Dead Ends (do NOT retry)
- Non-thinking evaluation (`enable_thinking=False`) or greedy thinking decoding (causes repetition loops).
- Raw additive `lr_scales >= 1e-4` on lattice scales (causes explosion; use multiplicative `alpha` now in `recover_lattice_scales`).
- `DynamicCache` + synchronous batching in HF `generate()` for thinking eval (46 ms/step CPU launch bound + allocator OOM retries; always use `scripts/fast_eval_thinking.py`).
- Passing `attn_mask` to PyTorch SDPA on static caches (disables FlashAttention, 4.3× slower).
- Per-column budget-reserve lattice GPTQ (`encode_gptq_lattice`), wrong Cholesky factorizations (`C = Linv.T`), `torch.compile(..., dynamic=True)` in lattice encoder loop, CUPTI profiler with CUDA graphs, `model.to(dtype=...)` on reload (casts fp32 RoPE `inv_freq`), `model.tie_weights()` after replacing embeddings.
- Pre-fix loader artifacts (`results/search_4b_*`, `results/control_4b_identity.json`) and pre-thinking baselines (`results/baseline_*` without `_thinking_`) for compression decisions.
