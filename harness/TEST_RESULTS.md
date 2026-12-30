# Harness test results (this session)

Command:
```bash
cd /workspace/qwen_compression
source /venv/main/bin/activate
python -m unittest harness.test_harness -v
```
Result: **14/14 tests passed** (tiny-random Qwen3.5 config integration included;
no full 4B load was attempted because the 4B shards were still downloading).

Covered:
- activation-weighted SVD factorization (`FactorizedLinear`) shapes, error,
  full-rank exactness, accounting;
- compact sparsification mask/top-k, honest bytes including int32 indices,
  dense-mask honesty (`new_bytes == old_bytes`), int8 reference baseline;
- VQ: Lehmer permutation rank encode/decode (G=8,16), group-size divisor
  fallback (16/8/4/2), exact signed-permutation roundtrip with supplied
  codebook, k-means VQ module forward and exact accounting
  (`K*G + 2*n_groups` stored params, `10*n_groups` code bytes for G=16);
- gated-MLP pruning: exact equivalence to sliced `act(gate)*up @ down[:, keep]^T`,
  shape/param accounting, activation importance collection on tiny Qwen3.5
  (linear+full attention hybrid, 4 layers);
- tiny Qwen3.5 pipeline end-to-end: prune -> SVD -> sparsify -> VQ -> 1-step
  hidden-MSE distill, per-stage JSON reports, checkpoint save/reload with
  `init_empty_weights` meta construction + `assign=True`, reloaded outputs
  match compressed model (`atol=1e-5`), reloaded accounting identical;
- fidelity guardrail (pass on 4%/2.5% drops; fail on 25% LiveBench coding drop);
- stage spec parser and preset CLI/help.

Not run yet:
- Full Qwen3.5-4B forward/benchmark smoke (blocked on completion of the
  2-shard download owned by another task; shard 1 finished but shard 2 was
  still pending at handoff).
- MMLU-Pro/LiveBench accuracy numbers for compressed models: use
  `harness.eval_compressed` and/or a `--fidelity-callback` against the shared
  evaluator once the baseline eval exists.

Known limitations / honesty notes:
- VQ permutation codes are only trained by k-means on canonicalized weight
  groups (no task-aware codebook fine-tuning); expect nontrivial weight error
  at K=256; benchmark guardrail must be checked.
- `Fast` preset compression amounts are deliberately bounded: prune 15% MLP
  units, SVD on 8 attention projections (r=256), 85% sparse on 8 MLP matrices,
  VQ K=256 on 2 largest attention matrices, 10 hidden-MSE recovery steps.
  Sizes/ratios can be changed via `--stages`.
- Distillation uses hidden-state MSE at decoder layer outputs (default last
  layer), not full logit KL; only compressed-module weights are trained.
- Sparse compact stores int32 indices; byte savings require sufficient
  sparsity (85% gives ~0.9 bytes/original weight vs 2 bytes bf16; at 50%
  sparsity it is larger than dense bf16). Dense-zero masks are reported as no
  byte savings.
- Decode speed for sparse/VQ modules uses a cached dense reconstruction after
  first call; this measures a practical evaluation path, not a fused sparse/VQ
  kernel. VRAM during first forward includes the temporary dense cache.
- Lattice codes / SMT switches / symbolic code layers from compression.md are
  not implemented (ARC-specific or out of scope for this harness).
