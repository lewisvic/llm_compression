# Qwen3.5 Compression Handover

## Goal and constraints
- Follow `/workspace/PROGRESS.md`: set up Qwen/Qwen3.5-4B fast in `transformers`, download MMLU-Pro + LiveBench, run quick 100-example benchmark, build/test a compression harness following `/workspace/compression.md`, applied to same data.
- Fidelity target: compressed model **within 5% of original on MMLU-Pro and every LiveBench category**. Validate on 4B, then try Qwen3.5-9B. Qwen4-35B-A3B is reference only.
- Reference result from `compression.md`: Qwen4-35B-A3B compressed 56.8B -> 4.0B stored params (~14.2x params, ~4x less HBM, ~4 effective bits/original param) while staying within 5% on MMLU-Pro and every LiveBench category. We are **not yet at that target**.
- Host: 2x RTX 3090 24GB, 256 CPU, 503GB RAM, 64GB overlay disk. Python: `/venv/main/bin/python` (`source /venv/main/bin/activate`).
- All work: `/workspace/qwen_compression`.
- HF token at `/root/.hf_token`; **never print token value or write it into files/logs**.
- Use `HF_HOME=/workspace/qwen_compression/models/.hf_home` and `HF_TOKEN=$(cat /root/.hf_token)` when needed.

## Critical unresolved bug discovered at end of session: evaluation loader mismatch
**Do not trust prior compressed-vs-baseline guardrail comparisons until this is fixed and re-verified.**

1. **Baseline results were generated with `scripts/eval_benchmarks.py` loader:**
   - `AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True)` then `model.to(device)` (no `device_map` argument).
   - Baseline files: `results/baseline_4b.json`, `results/baseline_9b.json`.
   - In transformers 5.27.1, loading without `device_map` leaves reference `Qwen3_5RMSNormGated`/reference fallback path; with `use_kernels=False` it is numerically identical (tested max logit diff 0.0).

2. **`harness.pipeline.load_model_for_compression(... device_map="cuda:0")` uses a different numeric path:**
   - With `device_map="cuda:0"`, transformers kernelizes (`_use_kernels=True`, `_kernels_device=cuda:0`) and replaces modules (e.g. `Qwen3_5RMSNormGated` -> fused hub `FusedRMSNormGated`).
   - Same weights/config gave batch logits maxdiff ~11.16 vs baseline loader on a LiveBench batch; 98.7% argmax agreement.
   - Consequence: `scripts/search_candidates.py` control run with NO compression (`quant_int8:max_modules=0`) failed the IF guardrail (`0.4237` vs baseline `0.4738`) solely due loader mismatch. Its result is `results/control_4b_identity.json`; **all search outputs (`results/search_4b_int8g32_all.json`, `search_4b_int8g64_all.json`, `search_4b_vq8_k2048.json`) are invalid for guardrail comparisons.**

3. **`harness.pipeline.load_compressed_checkpoint` / `_construct_model_from_config` also differs numerically from baseline:**
   - It constructs the model from saved config via `AutoModelForImageTextToText.from_config` (config dtype bf16), loads state dict, and runs `model.to(dtype=...)`.
   - Non-persistent rotary buffers (`model.language_model.rotary_emb.inv_freq`, `.original_inv_freq`, visual equivalents) are initialized/cast in **bf16** instead of baseline **fp32**; restoring dtype afterward does not restore the lost values because the bf16 values were computed at init.
   - Test: from-config reconstructed model with original exact state dict gave max logit diff **~11.78** vs baseline loader on a LiveBench batch.
   - Consequence: prior `harness.eval_compressed` guardrail results (archived reports) are **not apples-to-apples** with `baseline_4b.json`/`baseline_9b.json`; some small-category failures may be loader artifacts. In particular archived 9B VQ4 "pass" and all prior 4B failures need re-evaluation after fixing loader equivalence.

### Required fix before continuing
- Make candidate/model eval use baseline-equivalent numerics:
  - In `scripts/search_candidates.py`, load original model with `AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, low_cpu_mem_usage=True)` then `.cuda()` (no `device_map`; optionally `use_kernels=False`), matching baseline.
  - In `load_compressed_checkpoint`/`_construct_model_from_config`, preserve/recompute rotary buffers in float32 exactly as baseline (e.g. instantiate rotary modules under float32 default dtype, copy original model's inv_freq if available, or avoid casting buffers). Avoid global `model.to(dtype)` casting non-persistent buffers.
  - Validate with an **identity/control** run: reconstructed original model or no-op checkpoint must produce exactly `results/baseline_4b.json` responses/scores (at least MMLU .55, LiveBench .161380, IF .47375, language .24353; no `guardrail` false).
- Optionally also verify 9B baseline equivalence similarly.

## Verified baseline results and settings
- **Qwen3.5-4B** (`results/baseline_4b.json`):
  - MMLU-Pro: **0.5500**; LiveBench overall: **0.161380**
  - LiveBench categories: coding **0.0**, data_analysis **0.134**, instruction_following **0.47375**, language **0.24353**, math **0.05**, reasoning **0.0**
  - Settings: greedy, `enable_thinking=False`, batch 8, LiveBench `max_new_tokens=256`, MMLU `max_new_tokens=32`; peak VRAM 12.86GB.
- **Qwen3.5-9B** (`results/baseline_9b.json`):
  - MMLU-Pro: **0.5900**; LiveBench overall: **0.150268**
  - LiveBench categories: coding **0.0**, data_analysis **0.10333**, instruction_following **0.45583**, language **0.22401**, math **0.05**, reasoning **0.0**
  - Settings: greedy, batch 4, 9B MMLU max32 / LiveBench max256; peak VRAM ~19.78GB.
- Data: `data/mmlu_pro_100.jsonl`, `data/livebench_100.jsonl`, plus full prepared files and `DATA_SUMMARY.md`; evaluator `scripts/eval_benchmarks.py`; `scripts/test_eval_scoring.py` 8 groups pass.
- Models: `models/Qwen3.5-4B` (~8.8GB), `models/Qwen3.5-9B` (~19GB); all files verified.

## Current state of compression experiments (caveat: loader mismatch)
- Harness: `harness/{model_utils,interventions,stages,pipeline,eval_compressed,test_harness}.py`; README/TEST_RESULTS; 14/14 unit tests passed before latest edits.
- Stage implementations: `prune_mlp`, `lowrank_svd`, `sparsify`, `vq` (permutation codes; uint16 template id + uint64 Lehmer/sign code = 10 bytes/group; group 16), `quant_int8`, `distill`, plus new group-int8 extension.
- Earlier aggressive configs (under old loader) had poor fidelity: prune 5% MMLU .55->.47; lowrank rank1024 8 modules ->.45; sparsify 80% ->.36; distill lr=1e-4 collapsed ->.13; VQ-only was most stable but current VQ coverage is modest:
  - 4B VQ32 K1024: 12.92% params / 10.15% bytes; archived eval failed data/language.
  - 4B VQ8: 3.23% params / 2.54% bytes; archived eval failed language.
  - 4B VQ4 / VQ2: failed IF/multiple under old loader.
  - 9B VQ4: 1.25% params / 0.98% bytes; archived eval (old loader) showed guardrail pass (`results/archive_reports/compressed_9b_vq4_eval.json`), checkpoint was deleted; regenerate if needed.
  - 9B VQ8: 2.49%/1.96%; archived eval failed MMLU 0.56 vs 0.59.
  - 4B int8 all: 14.31% bytes / params ~flat; archived eval failed data/IF.
  - 9B int8 all: 10.25% bytes; archived eval failed language only (-6.54%, 0.2094 vs 0.2240).
  - New group-int8 all attention: error ~0.55% (g32) / ~0.61% (g64) vs ~1.03% per-row; bytes reduction ~13.4-13.9%; search guardrails invalid due loader bug.
- **No final passing checkpoint is currently retained.** All large candidate checkpoints were deleted to free disk; compact reports/stage JSON are in `results/archive_reports/` and per-candidate directories (without checkpoints). Disk now ~30G used / 35G free.
- New code added in this session:
  - `harness/interventions.py`: `GroupInt8Linear`, `quantize_linear_int8_group(...)` (optional MSE scale search).
  - `harness/stages.py`: `stage_quant_int8` now accepts `group_size`, `mse_search`, `patterns`, `max_modules`, etc., returning `int8_group` stats.
  - `harness/pipeline.py`: manifest/save/load support for `int8_group`; **still has rotary-buffer loader bug described above**.
  - `scripts/search_candidates.py`: in-memory candidate evaluator (no checkpoint save), currently uses the flawed `load_model_for_compression(... device_map='cuda:0')`; fix before use.
  - `scripts/fidelity_callback.py`: supports `FIDELITY_MODEL_DIR` and `FIDELITY_BATCH_SIZE`, default batch8, MMLU max32.
- Note: `int8` is only a reference quantization baseline, not the paper's mechanistic compression. It does not reduce stored params much (scales counted; qweight counts as params), and full-int8 failed some categories under old eval. VQ permutation codes target real stored-param/byte reduction but currently only small coverage/configurations.

## Next steps (prioritized)
1. **Fix eval equivalence first** (search loader + compressed-checkpoint rotary buffers); verify identity control reproduces exact baseline scores/responses on 4B. Re-check archived candidates with fair eval.
2. Re-evaluate promising 4B configs fairly (VQ8/VQ4, group int8 all/MLP/partial, maybe VQ4 K2048) and 9B VQ4 (regenerate checkpoint via pipeline) to see actual guardrail status post-fix.
3. To approach 4x HBM (~4 bits/orig param; 4B target <=~2.27GB stored bytes), pursue lower-error/high-coverage methods:
   - group-wise int8/int4 + MSE/activation-aware quantization; extend patterns to MLP (`mlp\.(gate_proj|up_proj|down_proj)$`) and consider embedding compression;
   - better VQ/lattice codes (larger K, more iterations, residual/second-scale codes, tighter packing);
   - low-rank/SVD with activation-weighted recovery and careful calibration;
   - fix distillation recovery: use much lower lr (e.g. 1e-6..1e-5), AdamW/param groups, gradient clipping, stable output/hidden-state objective, evaluate on held-out dev (not eval 100); earlier lr1e-4 collapsed.
   - Candidate guardrail must be fair; small LiveBench categories (data 15, language 15, IF 20) are very sensitive to exact outputs.
4. Once a config passes, rerun `python -m harness.pipeline ... --out-dir results/<final>` to save reloadable checkpoint, run full 100-example eval with fixed loader, compare all categories vs `results/baseline_{4b,9b}.json`, record params/bytes/bits per original param, VRAM/speed. Free disk as needed; keep final artifacts.
5. Write final report with exact baseline/compressed scores, category table, compression ratios, methodology, honest limitations (VQ-only/quantization tests, aggressive stages failed, loader fix caveat, small category noise, int8 is baseline only, not 4x yet).

## Useful commands/paths
- Activate: `source /venv/main/bin/activate`; env `HF_HOME=/workspace/qwen_compression/models/.hf_home HF_TOKEN=$(cat /root/.hf_token)`.
- Pipeline: `python -m harness.pipeline --model models/Qwen3.5-4B --stages 'vq:K=1024,G=16,iters=8,max_matrices=8,min_dim=256' --device-map cuda:0 --calibration-data data/livebench_100.jsonl --calib-batches 8 --calib-seq-len 256 --fidelity-callback scripts/fidelity_callback.py:mmlu_dev --out-dir results/<name>`.
- Compressed eval: `python -m harness.eval_compressed --checkpoint results/<name>/checkpoint --model-dir models/Qwen3.5-4B --benchmarks mmlu_pro,livebench --limit 100 --device cuda:0 --output results/<name>/compressed_eval.json --max-new-tokens 256 --mmlu-max-new-tokens 32 --batch-size 8 --baseline-json results/baseline_4b.json --guardrail`.
- Search: `python scripts/search_candidates.py --model models/Qwen3.5-4B --stages '<spec>' --output results/search_x.json --baseline-json results/baseline_4b.json` (fix loader first).
- Key logs: `logs/`. Archived reports: `results/archive_reports/`. Baselines: `results/baseline_4b.json`, `results/baseline_9b.json`.
- Existing result directories: `results/compressed_4b_*`, `results/compressed_9b_*` contain JSON only now (no checkpoints).
