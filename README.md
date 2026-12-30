# Qwen3.5 Targeted / Mechanistic Compression (Qwen3.5-4B & Qwen3.5-9B)

Compression harness and experiments implementing techniques from the mechanistic-intervention
blog post (`docs/compression.md`, original `/workspace/compression.md`) and goals
(`docs/PROGRESS.md`) on **Qwen/Qwen3.5-4B** (then **Qwen/Qwen3.5-9B**), evaluated on
MMLU-Pro and LiveBench against fixed-loader baselines.

Remote: `git@github.com:lewisvic/llm_compression.git` (push is performed by the repo owner; SSH key not on instance).

## Environment & hardware
- Python: `/venv/main/bin/python` (Python 3.12, `transformers 5.27.1`, `torch 2.14.1+cu132`).
- GPUs: 2× NVIDIA RTX 3090 (24 GB each). Use `CUDA_VISIBLE_DEVICES=0` or `1` for independent 2-GPU jobs.
- Hugging Face cache: `HF_HOME=/workspace/qwen_compression/models/.hf_home` (or `$HF_HOME`).
- Token hygiene: HF token lives at `/root/.hf_token`. **Never print it or write it to files/logs.**
- Model directories expected locally (git-ignored):
  - `models/Qwen3.5-4B` (download: `HF_TOKEN=$(cat /root/.hf_token) /venv/main/bin/python scripts/download_model.py Qwen/Qwen3.5-4B models/Qwen3.5-4B`)
  - `models/Qwen3.5-9B`
- Do **not** install `flash-linear-attention` / `causal-conv1d` for benchmark runs: baselines used transformers' reference PyTorch fallbacks, and matching numerics requires identical kernels.

## Evaluation equivalence (critical, settled)
- Baseline loader (`scripts/eval_benchmarks.py`) calls `AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True)` then `.to(device)` — **no `device_map` argument to `from_pretrained`** (passing `device_map` enables fused hub kernels and changes logits by ~11 max-diff).
- `harness/pipeline.py:load_model_for_compression` and `load_compressed_checkpoint` replicate this exact numerics path (including fp32 non-persistent rotary buffers and generation config). Verified by `results/control_4b_identity_fixed.json` (200/200 responses character-identical, identical scores).
- `results/control_4b_identity.json`, `results/search_4b_*.json`, and `results/archive_reports/` predate the loader fix and are **invalid for guardrail comparisons** (retained only as historical artifacts).

## Data & calibration reproducibility
- `data/` contains local JSONL datasets and deterministic splits (`data/TIERS.json` manifest).
  - Quick-100 splits: `mmlu_pro_100.jsonl`, `livebench_100.jsonl` (baselines `results/baseline_4b.json`, `results/baseline_9b.json`).
  - Tier-1 splits: `mmlu_pro_2000.jsonl` (2,000 stratified, disjoint from quick-100), `livebench_200.jsonl` (200 proportional across all 6 LiveBench categories, disjoint from quick-100).
- Held-out calibration tensor `data/calib_heldout.pt` is git-ignored (regenerate on CPU in ~15s):
  ```bash
  /venv/main/bin/python scripts/build_calibration.py --model models/Qwen3.5-4B
  ```
  It strictly excludes all quick-100 and tier-1 questions/IDs (manifest in `data/CALIBRATION.json`).

## Guardrail tiers (`harness/guardrails.py`)
- `tier1` (iteration): MMLU-Pro ≤ 5% relative drop vs baseline; LiveBench (overall and each evaluated category) passes if within looser of ≤25% relative or ≤0.10 absolute drop (`limit = min(0.75*base, base - 0.10)`). Metrics not evaluated in a run are not failed; unevaluated baseline keys are listed in `baseline_keys_not_run`.
- `mmlu_only` (quick sanity): MMLU-Pro ≤ 5% relative drop only.
- `strict` (final validation): ≤ 5% relative drop on MMLU-Pro and **every** LiveBench category. LiveBench has 1,436 unique questions total, so final validation can use up to all 1,436 LiveBench items and a large disjoint MMLU-Pro split.

## Key scripts
- `scripts/make_eval_tiers.py` — build tier-1 splits (`data/mmlu_pro_2000.jsonl`, `data/livebench_200.jsonl`, `data/TIERS.json`).
- `scripts/run_tier_baseline.py` — run baseline MMLU on physical GPU 0 and LiveBench on GPU 1 concurrently, merge scores into one JSON with `scores_flat`.
- `scripts/search_candidates.py` — in-memory candidate evaluation with baseline-equivalent loader, calibration context, split files, and tier guardrails (no checkpoint saved during search).
- `scripts/build_calibration.py` — rebuild disjoint held-out calibration tokens.
- `harness/lattice.py` — lattice code (`z ∈ Z^16`, `‖z‖² ≤ 280`, `< 2^63` points; 1 int64 code per 16 weights = 4 bits/weight & 16× fewer stored integer items), rank/unrank, RTN and GPTQ lattice encoders.
- `harness/stages.py`, `harness/interventions.py`, `harness/pipeline.py` — compression stages, custom quantized/factorized modules, honest storage accounting (`account_model`), checkpoint save/load (`structure.json` + `state_dict.pt`).

## External dependencies (git-ignored)
- `third_party/livebench/`: shallow clone of https://github.com/LiveBench/LiveBench.git (official task scorers).
