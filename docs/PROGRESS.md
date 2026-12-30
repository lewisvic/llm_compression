# Handover: Qwen3.5 setup, benchmark, and compression harness

## Goal
1. Set up **Qwen/Qwen3.5-4B** (https://huggingface.co/Qwen/Qwen3.5-4B) with `transformers`, optimized to be fast.
2. Download **MMLU-Pro** and **LiveBench**.
3. Run a **quick 100-example benchmark** on both.
4. Build and test a **model compression harness** following `/workspace/compression.md` (mechanistic intervention / targeted compression), applied to the same MMLU-Pro + LiveBench datasets.
   - Per user clarification: validate methods quickly on **Qwen3.5-4B** (fits comfortably in 2x24GB VRAM), then try **Qwen3.5-9B** once validated. The larger Qwen in `compression.md` (Qwen4-35B-A3B) is the case-study reference only.
   - Fidelity target from `compression.md`: compressed model within **5% of original** on MMLU-Pro and on **every LiveBench category**.
5. Use deepseek v4.1-flash-1214 **subagents** (`subagent` tool, current model) for the work.

## Environment (already verified)
- Host: container on a Vast.ai instance, hostname `dabb245cac16`, `/root` cwd.
- GPUs: **2x NVIDIA RTX 3090, 24 GB each** (compute capability 8.6), driver 615.71.09, CUDA 13.4 host.
- CPU/RAM/disk: 256 cores, 503 GB RAM, 64 GB overlay disk (plenty free so far).
- Python: **`/venv/main/bin/python`** (activate with `source /venv/main/bin/activate`), Python 3.12.16.
- Installed in `/venv/main`: `torch 2.14.1+cu132` (CUDA available, 2 devices), `huggingface_hub 2.8.0`, `transformers 5.27.1`, `datasets 5.2.0`, `accelerate 1.16.0`, `safetensors`, `sentencepiece`, `protobuf`.
- HF token: stored at **`/root/.hf_token`** (chmod 600). Use `export HF_TOKEN=$(cat /root/.hf_token)`; do not print it.
- Note: SSH routing dropped with ECONNREFUSED; user is restarting pi directly on the machine. All work lives in the remote filesystem.

## Current progress
### Created dirs
`/workspace/qwen_compression/{models,data,scripts,results,harness,logs}`

### Files created
- `/workspace/qwen_compression/scripts/download_model.py` — snapshot_download helper (`HF_HOME` defaults to `models/.hf_home`).
- `/workspace/qwen_compression/logs/download_4b.log` + `logs/download_4b.pid`.
- `/workspace/qwen_compression/third_party/livebench/` — shallow clone of `https://github.com/LiveBench/LiveBench.git` (official code/evaluators; data not needed, HF datasets used).

### In progress at handover
- **Qwen3.5-4B download** running in background (`snapshot_download` to `/workspace/qwen_compression/models/Qwen3.5-4B`), authenticated with token. Was ~1.1 GB of ~9.34 GB at ~10 MB/s when checked; process may have died when the container/SSH dropped.
  - Check / resume:
    ```bash
    cd /workspace/qwen_compression
    export HF_HOME=/workspace/qwen_compression/models/.hf_home HF_TOKEN=$(cat /root/.hf_token)
    /venv/main/bin/python scripts/download_model.py Qwen/Qwen3.5-4B /workspace/qwen_compression/models/Qwen3.5-4B
    ```
  - Model facts: repo `Qwen/Qwen3.5-4B`, architecture `Qwen3_5ForConditionalGeneration`, `model_type: qwen3_5` (multimodal image-text-to-text wrapper; language model inside). ~9.34 GB total, 2 safetensors shards + index.
  - **Qwen3.5-9B** (`Qwen/Qwen3.5-9B`) is ~19.33 GB, same architecture. Not downloaded yet.
  - Other family models exist: 2B, 0.8B, 27B, 35B-A3B, etc.

### Datasets inspected but NOT yet saved locally
- **MMLU-Pro** `TIGER-Lab/MMLU-Pro`: `test` = 12,032 rows, `validation` = 70. Fields: `question_id, question, options (list), answer (letter), answer_index, cot_content, category, src`; 14 categories. Load via `datasets.load_dataset("TIGER-Lab/MMLU-Pro", split="test")`.
- **LiveBench** via HF org `livebench`, split `test`:
  - `livebench/language`: 190 rows, tasks `connections, plot_unscrambling, typos`; fields `question_id, category, ground_truth, turns (list[str]), group, movie_name, release_date, task, ...`
  - `livebench/reasoning`: 200 rows, tasks `spatial, web_of_lies_v2, zebra_puzzle`; adds `level`
  - `livebench/math`: 368 rows, tasks `AMPS_Hard, math_comp, olympiad`; adds `subtask, year, hardness, expressions, release_date`
  - `livebench/data_analysis`: 150 rows, tasks `cta, tablejoin, tablereformat`
  - `livebench/instruction_following`: 400 rows, tasks `paraphrase, simplify, story_generation, summarize`; adds `instruction_id_list, kwargs, task_prompt, release_date, citation`
  - `livebench/coding`: parquet ~245 MB, fields include `turns, question_title, public_test_cases, private_test_cases, original_json, ...`; loading via `load_dataset` timed out once, can read parquet directly.
  - Other HF repos: `livebench/model_answer`, `livebench/model_judgment`, `livebench/liveswebench`, `livebench/liveswebench-patches`.
- Planned canonical saved artifacts: local parquet/jsonl under `/workspace/qwen_compression/data/`, plus deterministic **100-example quick sets**:
  - MMLU-Pro: 100 stratified across 14 categories (seed 42), prompt = question + options A..J, answer = letter; score exact letter.
  - LiveBench: 100 total stratified across categories/tasks (include all categories, e.g. ~20 math/reasoning/IF, ~15 language/data_analysis, ~5-10 coding), prompt from `turns`, category-specific scoring. Official evaluator code is in `third_party/livebench/livebench/` to copy task scoring where feasible; `instruction_following` may need IFEval-style checks or an approximate/format-compliance metric.

## Next steps (suggested)
1. Check/restart 4B download; verify `AutoProcessor`/`AutoModelForImageTextToText` (or `Qwen3_5ForConditionalGeneration`) loads in bf16 with `attn_implementation="sdpa"` (flash-attn optional; 3090 is Ampere, SDPA works; `torch.compile` / static cache for speed). Measure tokens/s and VRAM.
2. Save MMLU-Pro + LiveBench local data + canonical 100-example splits; write shared eval script under `scripts/eval_benchmarks.py`.
3. Launch subagent(s) (model deepseek v4.1-flash-1214) for fast inference + 100-example benchmark on 4B; report accuracy/speed to `/workspace/qwen_compression/results/`.
4. Build compression harness under `/workspace/qwen_compression/harness/`:
   - Read `/workspace/compression.md` for full methodology. Core stages: FFN unit pruning by output contribution; Chebyshev/polynomial + low-rank approximation of near-linear FFN layers; FFN weight sparsification + short activation/output-matching distillation; activation-weighted SVD low-rank factorization of attention projections; attention token-histogram simplifications; permutation/block vector quantization (groups of 16, shared 1024 templates, permutation+sign codes); optional symbolic/code layers and SMT switches.
   - For a general LLM harness, implement practical versions: activation-calibrated importance pruning of MLP neurons; activation-weighted SVD low-rank factorization of linear projections (attention/MLP); magnitude/top-k weight sparsification with optional fine-tune/distillation; block vector quantization (k-means codebook + canonical sign/permutation assignment) and honest storage accounting; evaluate after each stage on dev data; enforce no-more-than-5%-drop guardrails per benchmark/category; save compressed checkpoint/state dict + report (params, effective bits/param, size/VRAM, decode speed, scores).
   - Test end-to-end on Qwen3.5-4B first (e.g., 20-50 dev examples per stage, confirm final 100-example benchmark), then replicate/validate on Qwen3.5-9B on the 2x24GB GPUs (device_map auto / shard across both; 9B bf16 ~19.3GB).
5. Final report with baseline vs compressed scores, compression ratio, memory/speed, and file paths.

## Important notes
- Do not put the HF token value in files/logs; reference `/root/.hf_token` only.
- Keep disk usage in mind (64 GB overlay): 4B (9.3 GB) + 9B (19.3 GB) + checkpoints/datasets could get close; clean HF cache copies where safe and avoid duplicate full copies.
- `compression.md` is a blog post, not a spec; harness design should faithfully adapt its techniques with honest measurements on MMLU-Pro/LiveBench.
