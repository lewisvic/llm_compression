"""Unit and integration tests for the compression harness.

Run:
  cd /workspace/qwen_compression
  source /venv/main/bin/activate
  python -m unittest harness.test_harness -v
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from harness import interventions as iv
from harness import stages as st
from harness import pipeline as pl
from harness.model_utils import find_mlp_modules


class GatedMLP(nn.Module):
    def __init__(self, hidden=16, inter=32):
        super().__init__()
        self.hidden_size = hidden
        self.intermediate_size = inter
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class TestFactorized(unittest.TestCase):
    def test_activation_weighted_svd_and_module(self):
        torch.manual_seed(0)
        lin = nn.Linear(64, 32, bias=True)
        # Low-rank-ish input distribution with correlation.
        z = torch.randn(256, 12)
        B = torch.randn(12, 64)
        X = z @ B + 0.05 * torch.randn(256, 64)
        info = iv.factorize_linear_activation_weighted(lin, X, rank=12, compute_device=torch.device("cpu"))
        self.assertEqual(info["weight_a"].shape, (12, 64))
        self.assertEqual(info["weight_b"].shape, (32, 12))
        self.assertLess(info["rel_output_error_weighted"], 0.2)
        self.assertLess(info["rel_frob_error_cast"], 1.0)
        self.assertLess(info["new_params"], info["old_params"])

        mod = iv.replace_linear_with_factorized(lin, info)
        self.assertIsInstance(mod, iv.FactorizedLinear)
        x = X[:17]
        out_ref = lin(x)
        out_mod = mod(x)
        rel = (out_mod - out_ref).pow(2).sum().sqrt() / (out_ref.pow(2).sum().sqrt() + 1e-9)
        self.assertAlmostEqual(float(rel.detach()), info["rel_output_error_weighted"], places=2)
        self.assertLess(float(rel), 0.2)
        stats = mod.storage_stats()
        self.assertEqual(stats["kind"], "factorized")
        self.assertEqual(stats["stored_params"], 12 * 64 + 32 * 12 + 32)
        self.assertEqual(stats["integer_elements"], 0)

    def test_full_tensor_svd_exactness(self):
        torch.manual_seed(1)
        lin = nn.Linear(32, 16, bias=False)
        X = torch.randn(128, 32)
        # Rank = min(out,in)=16 should reconstruct nearly exactly (ridge tiny).
        info = iv.factorize_linear_activation_weighted(lin, X, rank=16, ridge=1e-8, compute_device=torch.device("cpu"))
        self.assertLess(info["rel_frob_error_fp32"], 1e-3)
        self.assertLess(info["rel_output_error_weighted"], 1e-3)


class TestSparse(unittest.TestCase):
    def test_compact_sparse_mask_and_accounting(self):
        torch.manual_seed(2)
        lin = nn.Linear(64, 32, bias=False)
        W0 = lin.weight.detach().clone()
        info = iv.sparsify_linear(lin, sparsity=0.8, mode="compact")
        mod = info["module"]
        self.assertIsInstance(mod, iv.SparseLinear)
        self.assertEqual(info["nnz"], int(torch.ceil(torch.tensor(0.2 * 32 * 64)).item()))
        self.assertEqual(mod.values.numel(), info["nnz"])
        self.assertEqual(mod.indices.dtype, torch.int32)
        # kept values are the largest magnitudes
        kept = W0.reshape(-1)[mod.indices.long()]
        self.assertTrue(torch.allclose(kept.abs().sort().values,
                                       W0.abs().reshape(-1).sort().values[-info["nnz"]:]))
        # storage accounting includes int32 indices
        self.assertEqual(info["stored_params"], info["nnz"])
        self.assertEqual(info["integer_bytes"], info["nnz"] * 4)
        itemsize = mod.values.element_size()
        self.assertEqual(info["stored_bytes"], info["nnz"] * itemsize + info["nnz"] * 4)
        self.assertLess(info["stored_bytes"], info["old_bytes"])
        x = torch.randn(4, 64)
        ref = F.linear(x, W0)
        out = mod(x)
        rel = (out - ref).pow(2).sum().sqrt() / (ref.pow(2).sum().sqrt() + 1e-9)
        self.assertGreater(float(rel), 0.1)
        self.assertLess(float(rel), 0.9)

    def test_dense_mask_mode_is_honest(self):
        torch.manual_seed(3)
        lin = nn.Linear(32, 16, bias=False)
        info = iv.sparsify_linear(lin, sparsity=0.5, mode="dense")
        self.assertEqual(info["new_bytes"], info["old_bytes"])
        self.assertEqual(info["stored_bytes"], info["old_bytes"])
        self.assertEqual(info["integer_bytes"], 0)
        self.assertAlmostEqual(info["density"], 0.5, delta=0.02)

    def test_int8_reference(self):
        torch.manual_seed(4)
        lin = nn.Linear(64, 32, bias=True)
        info = iv.quantize_linear_int8(lin)
        mod = info["module"]
        self.assertIsInstance(mod, iv.Int8Linear)
        self.assertLess(info["rel_frob_error"], 0.02)
        self.assertLess(info["new_bytes"], info["old_bytes"])


class TestVQ(unittest.TestCase):
    def test_permutation_rank_roundtrip(self):
        torch.manual_seed(5)
        for g in (8, 16):
            n = 128
            order = torch.stack([torch.randperm(g) for _ in range(n)])
            rank = iv.encode_permutations(order)
            pbits = iv.permutation_bits(g)
            self.assertTrue(int(rank.max()) < (1 << pbits))
            dec = iv.decode_permutations(rank, g)
            self.assertTrue(torch.equal(order, dec))

    def test_group_size_fallback(self):
        self.assertEqual(iv.choose_group_size(2560, (16, 8, 4, 2)), 16)
        self.assertEqual(iv.choose_group_size(9216, (16, 8, 4, 2)), 16)
        self.assertEqual(iv.choose_group_size(24, (16, 8, 4, 2)), 8)
        self.assertEqual(iv.choose_group_size(18, (16, 8, 4, 2)), 2)
        self.assertEqual(iv.choose_group_size(17, (16, 8, 4, 2)), 1)

    def test_exact_signed_permutation_roundtrip_with_codebook(self):
        torch.manual_seed(6)
        out_f, in_f, g, k = 16, 32, 8, 8
        templates = torch.rand(k, g)
        templates = torch.sort(templates, dim=1, descending=True).values
        # Build groups that are exact signed permutations of templates.
        W = torch.empty(out_f, in_f)
        for i in range(out_f):
            for j in range(in_f // g):
                tid = int(torch.randint(0, k, (1,)))
                order = torch.randperm(g)
                signs = torch.randint(0, 2, (g,)) * 2 - 1
                # Reconstruction convention: g_hat[order[pos]] = sign[pos]*template[pos]
                grp = torch.empty(g)
                grp[order] = signs.float() * templates[tid]
                W[i, j * g:(j + 1) * g] = grp
        enc = iv.vq_encode_weights(W, k=k, group_size=g, provided_codebook=templates,
                                   device=torch.device("cpu"))
        W_hat = iv.vq_decode_weights(enc["codebook"], enc["template_ids"], enc["sym_codes"],
                                     W.shape, g, perm_bits=enc["perm_bits"],
                                     out_dtype=W.dtype)
        self.assertLess(float((W_hat - W).abs().max()), 1e-4)

    def test_kmeans_vq_module_accounting_forward(self):
        torch.manual_seed(7)
        lin = nn.Linear(64, 32, bias=False)
        W0 = lin.weight.detach().clone()
        enc = iv.vq_encode_weights(W0, k=8, group_size=16, iters=4, device=torch.device("cpu"))
        self.assertEqual(enc["n_groups"], 64 * 32 // 16)
        self.assertEqual(enc["template_ids"].dtype, torch.uint16)
        self.assertEqual(enc["sym_codes"].dtype, torch.uint64)
        W_hat = iv.vq_decode_weights(enc["codebook"], enc["template_ids"], enc["sym_codes"],
                                     (32, 64), 16, perm_bits=enc["perm_bits"],
                                     out_dtype=torch.float32)
        rel = float((W_hat - W0).pow(2).sum().sqrt() / (W0.pow(2).sum().sqrt() + 1e-9))
        self.assertLess(rel, 1.0)
        mod = iv.VQLinear(64, 32, 16, 8, bias=False, dtype=torch.float32,
                          codebook=enc["codebook"], perm_bits=enc["perm_bits"])
        with torch.no_grad():
            mod.template_ids.copy_(enc["template_ids"])
            mod.sym_codes.copy_(enc["sym_codes"])
        x = torch.randn(5, 64)
        out = mod(x)
        ref = F.linear(x, W_hat)
        self.assertTrue(torch.allclose(out, ref, atol=1e-5))
        stats = mod.storage_stats()
        ng = 64 * 32 // 16
        self.assertEqual(stats["stored_params"], 8 * 16 + 2 * ng)
        self.assertEqual(stats["integer_elements"], 2 * ng)
        self.assertEqual(stats["integer_bytes"], 2 * ng + 8 * ng)
        self.assertEqual(stats["stored_bytes"], 8 * 16 * 4 + 10 * ng)
        self.assertLess(stats["stored_bytes"], 32 * 64 * 4)


class TestPruning(unittest.TestCase):
    def test_prune_mlp_shapes_and_equivalence(self):
        torch.manual_seed(8)
        mlp = GatedMLP(hidden=16, inter=32)
        x = torch.randn(4, 7, 16)
        keep = [1, 5, 7, 9, 20, 31]
        old_out = mlp(x)
        with torch.no_grad():
            gate = mlp.gate_proj(x)
            up = mlp.up_proj(x)
            act_keep = (mlp.act_fn(gate) * up)[..., keep]
            down_w = mlp.down_proj.weight[:, keep]
            expected = (act_keep.reshape(-1, len(keep)) @ down_w.t()).reshape(4, 7, 16)
        rep = iv.prune_mlp_layer(mlp, keep)
        self.assertEqual(mlp.gate_proj.weight.shape, (len(keep), 16))
        self.assertEqual(mlp.up_proj.weight.shape, (len(keep), 16))
        self.assertEqual(mlp.down_proj.weight.shape, (16, len(keep)))
        self.assertEqual(rep["removed_params"], 3 * 16 * (32 - len(keep)))
        new_out = mlp(x)
        self.assertTrue(torch.allclose(new_out, expected, atol=1e-5))
        self.assertFalse(torch.allclose(new_out, old_out, atol=1e-3))

    def test_collect_importance_and_prune_stage_on_tiny_qwen(self):
        model, cfg = make_tiny_model()
        batches = [torch.randint(0, cfg.text_config.vocab_size, (1, 16)) for _ in range(2)]
        imp = iv.collect_mlp_importance(model, batches)
        self.assertEqual(sorted(imp.keys()), [0, 1, 2, 3])
        for idx in imp:
            self.assertEqual(imp[idx]["importance"].shape[0], cfg.text_config.intermediate_size)
            self.assertGreaterEqual(float(imp[idx]["importance"].min()), 0.0)
        rep = st.stage_prune_mlp(model, batches, {"ratio": 0.25})
        self.assertEqual(rep["pruned_layers"], 4)
        mlps = find_mlp_modules(model)
        for _, _, mlp in mlps:
            self.assertEqual(mlp.gate_proj.out_features, 48)
        self.assertGreater(rep["total_removed_params"], 0)


def make_tiny_model(seed: int = 0):
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    torch.manual_seed(seed)
    text = dict(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, full_attention_interval=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        max_position_embeddings=512, hidden_act="silu", attention_bias=False,
        tie_word_embeddings=True, rms_norm_eps=1e-6, dtype="float32", attention_dropout=0.0,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 0.25, "mrope_interleaved": True,
                         "mrope_section": [3, 3, 2]},
    )
    vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                  out_hidden_size=32, in_channels=3, patch_size=16, spatial_merge_size=2,
                  temporal_patch_size=2, num_position_embeddings=16,
                  hidden_act="gelu_pytorch_tanh")
    cfg = Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=True)
    model = Qwen3_5ForConditionalGeneration(cfg)
    model.eval()
    return model, cfg


class TestTinyQwenPipeline(unittest.TestCase):
    def test_tiny_pipeline_save_reload(self):
        model, cfg = make_tiny_model(seed=11)
        batches = [torch.randint(0, cfg.text_config.vocab_size, (1, 16)) for _ in range(2)]
        test_ids = torch.randint(0, cfg.text_config.vocab_size, (1, 12))
        stage_list = [
            {"stage": "prune_mlp", "cfg": {"ratio": 0.25}},
            {"stage": "lowrank_svd", "cfg": {
                "rank": 4, "max_modules": 2, "max_tokens": 64, "min_dim": 8,
                "device": "cpu", "patterns": [r"self_attn\.q_proj$"],
            }},
            {"stage": "sparsify", "cfg": {
                "sparsity": 0.5, "max_modules": 2, "min_dim": 8, "mode": "compact",
                "patterns": [r"mlp\.down_proj$"],
            }},
            {"stage": "vq", "cfg": {
                "K": 4, "G": 8, "iters": 3, "max_matrices": 1, "min_dim": 8,
                "device": "cpu", "patterns": [r"linear_attn\.out_proj$"],
            }},
            {"stage": "distill", "cfg": {"steps": 1, "lr": 1e-4, "max_batches": 1}},
        ]
        with tempfile.TemporaryDirectory() as td:
            res = pl.run_compression_core(
                model, stage_list, batches, out_dir=td,
                eval_batches=batches[:1], max_eval_batches=1, verbose=False,
            )
            self.assertTrue(os.path.exists(os.path.join(td, "report.json")))
            for i in range(len(stage_list)):
                name = stage_list[i]["stage"]
                self.assertTrue(os.path.exists(os.path.join(td, f"stage_{i+1:02d}_{name}.json")))
            ckpt = os.path.join(td, "checkpoint")
            for fn in ("config.json", "structure.json", "state_dict.pt", "manifest.json"):
                self.assertTrue(os.path.exists(os.path.join(ckpt, fn)))
            self.assertLess(res["final_accounting_summary"]["current_params"],
                            res["baseline_accounting"]["stored_params"])
            self.assertLess(res["final_accounting_summary"]["current_bytes"],
                            res["baseline_accounting"]["stored_bytes"])
            self.assertEqual(len([r for r in res["stage_reports"] if "stage_error" in r]), 0,
                             msg=[r.get("stage_error") for r in res["stage_reports"] if "stage_error" in r])
            # Reload and compare outputs exactly-ish.
            model.eval()
            with torch.no_grad():
                h_orig = pl.forward_text_hidden(model, test_ids)
            loaded = pl.load_compressed_checkpoint(ckpt, device="cpu", dtype=torch.float32)
            with torch.no_grad():
                h_load = pl.forward_text_hidden(loaded, test_ids)
            self.assertTrue(torch.allclose(h_orig, h_load, atol=1e-5, rtol=1e-4),
                            msg=f"max diff {(h_orig-h_load).abs().max()}")
            # Check custom modules survived reload.
            kinds = [m.storage_stats()["kind"] for m in loaded.modules() if isinstance(m, iv.CUSTOM_MODULE_TYPES)]
            self.assertIn("factorized", kinds)
            self.assertIn("sparse_compact", kinds)
            self.assertIn("vq_permutation", kinds)
            acct_loaded = st.account_model(loaded)
            self.assertEqual(acct_loaded["stored_params"], res["final_accounting"]["stored_params"])
            self.assertEqual(acct_loaded["stored_bytes"], res["final_accounting"]["stored_bytes"])

    def test_guardrail_function(self):
        base = {"mmlu_pro": 0.8, "livebench": {"math": 0.5, "coding": 0.4}}
        ok = {"mmlu_pro": 0.78, "livebench": {"math": 0.48, "coding": 0.39}}
        g = st.check_fidelity_guardrail(base, ok, max_relative_drop=0.05)
        self.assertTrue(g["pass"])
        bad = {"mmlu_pro": 0.78, "livebench": {"math": 0.48, "coding": 0.30}}
        g2 = st.check_fidelity_guardrail(base, bad, max_relative_drop=0.05)
        self.assertFalse(g2["pass"])
        self.assertFalse(g2["metrics"]["livebench/coding"]["pass"])

    def test_stage_spec_parser(self):
        stages = pl.parse_stage_spec("prune_mlp:ratio=0.15;svd:rank=128,max_modules=8;vq:K=256,patterns=['a']")
        self.assertEqual([s["stage"] for s in stages], ["prune_mlp", "svd", "vq"])
        self.assertAlmostEqual(stages[0]["cfg"]["ratio"], 0.15)
        self.assertEqual(stages[1]["cfg"]["rank"], 128)
        self.assertEqual(stages[2]["cfg"]["K"], 256)


if __name__ == "__main__":
    unittest.main()
