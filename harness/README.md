# Qwen3.5 compression harness

Practical adaptation of `/workspace/compression.md` for Qwen3.5-4B
(`Qwen3_5ForConditionalGeneration`, hybrid `linear_attention` GatedDeltaNet +
`full_attention`, gated SiLU MLP). All module discovery is from the loaded model
(no hard-coded layer names/sizes).

## Files

- `harness/model_utils.py` — model/text-backbone discovery, named-module finders
  (MLP, decoder layers, eligible `nn.Linear`), device-aware forwards, causal LM
  loss proxy.
- `harness/interventions.py` — interventions and custom modules:
  - `FactorizedLinear` + activation-weighted SVD (`factorize_linear_activation_weighted`)
  - `SparseLinear` compact values+int32 indices (plus dense-mask mode)
  - `VQLinear` template + signed-permutation codes
    (group size G, k-means templates, Lehmer-rank permutation + sign bits packed
    into one uint64; uint16 template id; exactly 10 bytes/group for G=16)
  - `Int8Linear` row-wise int8 reference baseline
  - activation-calibrated MLP unit importance + structured pruning
    (`collect_mlp_importance`, `prune_mlp_layer`)
  - bounded hidden-state MSE recovery (`distill_recover`)
- `harness/stages.py` — stage registry, calibration JSONL/text loading and
  tokenization, honest accounting, VRAM/decode-speed measurement, fidelity
  guardrail, `run_stage`.
- `harness/pipeline.py` — CLI, presets (`smoke`, `fast`, `size`, `speed`) or
  explicit `--stages`, per-stage reports, checkpoint save/reload.
- `harness/eval_compressed.py` — evaluates a compressed checkpoint using
  `scripts/eval_benchmarks.py` functions (read-only import) and optional
  baseline guardrail check.
- `harness/test_harness.py` — unit + tiny-random-Qwen3.5 integration tests.

## Stages

1. `prune_mlp`: collects per-unit output-contribution norms
   `mean((act_n(x) * ||down[:, n]||)^2)` on calibration forwards, keeps top-k
   units per selected MLP layer, slices `gate_proj`/`up_proj` rows and
   `down_proj` columns.
2. `lowrank_svd`: collects input activations; computes activation-weighted SVD
   minimizing `||(W - BA) L||_F` with `C = X^T X + ridge I = L L^T`, replaces
   eligible `nn.Linear` with `FactorizedLinear` (exact two-matrix params).
   Reports float32 and cast weight errors plus weighted output error.
3. `sparsify`: magnitude top-k per selected linear; compact mode stores values +
   int32 indices (indices counted in bytes, not parameters; dense zeroing mode
   is also available but honestly reports no byte savings).
4. `vq`: permutation-code VQ on selected linear weights (largest matrices by
   default). Groups of G (16/8/4/2 divisor fallback), k-means canonical
   templates, two integer codes per group (uint16 id + uint64 Lehmer-rank/sign
   code), exact storage accounting.
5. `distill`: short bounded MSE recovery against teacher hidden states cached
   before compression (only compressed-module weights trainable by default).
6. `quant_int8`: optional reference baseline.

## Accounting honesty

`account_model` counts every stored tensor element as a parameter, including
VQ template ids + packed symmetry codes (blog convention) and reports integer
code bytes separately. `bits_per_original_param = stored_bytes * 8 /
original_params`; `bits_per_stored_item = stored_bytes * 8 / stored_params`.
Sparse compact counts `values` as params and `int32 indices` as bytes only
(matching the blog's sparse position-index convention). Dense zero masks are
explicitly reported as not reducing bytes. Checkpoint disk file size is also
recorded separately (`checkpoint_manifest.state_dict_file_bytes`).

## Checkpoint format

`<out_dir>/checkpoint/` contains:

- `config.json` — HF model config
- `structure.json` — custom module specs and pruned MLP intermediate sizes
- `state_dict.pt` — all tensors (model params + custom codebooks/codes/indices)
- `manifest.json` — accounting, format version, file size

Reload with `harness.pipeline.load_compressed_checkpoint(dir, device=..., dtype=...)`.
The loader constructs an empty meta model, reconstructs structural/custom
modules, then loads weights with `assign=True`; non-persistent buffers (e.g.
RoPE `inv_freq`) are built normally on CPU.

## Recommended commands

Fast reduced-budget preset (minutes on 2x3090):
```bash
source /venv/main/bin/activate
cd /workspace/qwen_compression
export HF_HOME=$PWD/models/.hf_home
python -m harness.pipeline \
  --model models/Qwen3.5-4B --preset fast \
  --calibration-data data/livebench_100.jsonl \
  --calib-batches 8 --calib-seq-len 256 \
  --out-dir results/fast_run
```

Custom explicit stages:
```bash
python -m harness.pipeline --model models/Qwen3.5-4B \
  --stages 'prune_mlp:ratio=0.15;lowrank_svd:rank=256,max_modules=8,max_tokens=1024,min_dim=256;sparsify:sparsity=0.85,max_modules=8,min_dim=256;vq:K=256,G=16,iters=8,max_matrices=2,min_dim=256;distill:steps=10,max_batches=4' \
  --calibration-data data/livebench_100.jsonl \
  --out-dir results/custom_run --measure-speed
```

Evaluate compressed checkpoint with the shared benchmark script:
```bash
python -m harness.eval_compressed \
  --checkpoint results/fast_run/checkpoint --model-dir models/Qwen3.5-4B \
  --benchmarks mmlu_pro,livebench --limit 100 --device cuda:0 \
  --output results/fast_run/compressed_eval.json \
  --baseline-json results/baseline_eval.json --guardrail
```

Or plug a benchmark callback directly into the pipeline:
`--fidelity-callback path.py:function` where `fn(model=..., stage=..., report=...)`
returns a nested dict of metric scores, plus `--baseline-scores-json` and
`--max-relative-drop 0.05` (use `--stop-on-guardrail-fail` to stop early).

## Tests

```bash
python -m unittest harness.test_harness -v
```
