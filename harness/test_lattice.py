"""Tests for lattice encoding, joint-group lattice GPTQ, stages, and tier guardrails."""
from __future__ import annotations

import tempfile
import unittest

import torch

from harness import stages as st
from harness.guardrails import compute_guardrail
from harness.lattice import (
    G_DIM,
    R_BOUND,
    build_lattice_table,
    encode_gptq_lattice_groups,
    lattice_rank,
    lattice_unrank,
    nearest_in_ball,
)


class TestLatticeCode(unittest.TestCase):
    def test_ball_bound_and_rank_roundtrip(self):
        torch.manual_seed(0)
        # Heavy-tailed and extreme-scale vectors that previously broke greedy-only reduction.
        v1 = torch.randn(4096, G_DIM) * torch.exp(torch.randn(4096, 1) * 4.0)
        v2 = torch.randn(4096, G_DIM) * 1e-4
        v3 = torch.randn(2048, G_DIM) * 100.0
        v4 = torch.full((64, G_DIM), 17.0)
        t = torch.cat([v1, v2, v3, v4], dim=0).cuda()
        z = nearest_in_ball(t)
        n2 = z.pow(2).sum(dim=1)
        self.assertLessEqual(int(n2.max().item()), R_BOUND)
        table, total = build_lattice_table(torch.device("cuda"))
        codes = lattice_rank(z, table)
        z_back = lattice_unrank(codes, table, total)
        self.assertTrue(torch.equal(z, z_back))

    def test_group_gptq_reduces_output_error(self):
        # Joint-group lattice GPTQ should reduce activation output error on correlated inputs vs RTN.
        from harness.lattice import encode_rtn_row_scale
        torch.manual_seed(1)
        dev = "cuda"
        rows, d = 64, 512
        B = torch.randn(d, d, device=dev) * 0.1 + torch.eye(d, device=dev)
        X = torch.randn(16384, d, device=dev) @ B
        H = (X.T @ X).float() / X.shape[0]
        from harness.lattice import compute_cholesky_hinv
        C = compute_cholesky_hinv(H.cpu(), dev, damp_pct=0.05)
        W = torch.randn(rows, d, device=dev) * 0.05
        table, total = build_lattice_table(torch.device(dev))
        c1, s1, _, _ = encode_gptq_lattice_groups(W, C, target_norm2=210.0, residual=False)
        z1 = lattice_unrank(c1.reshape(-1), table, total).reshape(rows, d).float()
        Q = (z1 * s1.float().view(rows, 1))
        rc1, rs1, _, _ = encode_rtn_row_scale(W, target_norm2=210.0, residual=False)
        zr = lattice_unrank(rc1.reshape(-1), table, total).reshape(rows, d).float()
        Qr = zr * rs1.float().view(rows, 1)
        err_gptq = (X @ (W - Q).T).norm() / (X @ W.T).norm()
        err_rtn = (X @ (W - Qr).T).norm() / (X @ W.T).norm()
        self.assertLess(err_gptq.item(), err_rtn.item() * 0.85)


class TestLatticeStageAndGuardrail(unittest.TestCase):
    def _tiny_model(self):
        from transformers import AutoConfig, AutoModelForImageTextToText
        cfg = AutoConfig.from_pretrained("models/Qwen3.5-4B")
        tc = cfg.text_config if hasattr(cfg, "text_config") else cfg
        tc.num_hidden_layers = 4
        tc.layer_types = list(tc.layer_types[:4])
        tc.num_attention_heads = 4
        tc.num_key_value_heads = 2
        if hasattr(tc, "linear_num_key_heads"):
            tc.linear_num_key_heads = 4
            tc.linear_num_value_heads = 8
        tc.vocab_size = 1000
        cfg.text_config = tc
        tc.eos_token_id = 2
        model = AutoModelForImageTextToText.from_config(cfg)
        for p in model.parameters():
            p.data = p.data.to(torch.bfloat16)
        model.eval()
        return model

    def test_stage_lattice_save_reload(self):
        from harness.pipeline import load_compressed_checkpoint, save_compressed_checkpoint
        model = self._tiny_model().to("cuda")
        batches = [torch.randint(10, 900, (2, 64), device="cuda") for _ in range(16)]
        base_acct = st.account_model(model)
        rep = st.run_stage(model, batches, "lattice", {
            "method": "rtn",  # fast tiny test of plumbing + sharing (GPTQ tested numerically above)
            "residual": False,
            "residual_patterns": ["down_proj"],
            "include_embed_tokens": True,
            "include_lm_head": True,
            "share_embed_lm_head": True,
            "min_dim": 16,
        })
        self.assertEqual(rep["lattice_modules"], len(rep["modules"]))
        acct = st.account_model(model)
        self.assertLess(acct["stored_bytes"], base_acct["stored_bytes"] * 0.85)
        self.assertLess(acct["custom_params"], 30_000_000)
        self.assertLess(acct["custom_bytes"], 250_000_000)
        lm_mod = model.get_submodule("lm_head")
        emb_mod = model.get_input_embeddings()
        self.assertIs(lm_mod.codes, emb_mod.codes)
        self.assertEqual(lm_mod.storage_stats()["stored_bytes"], emb_mod.storage_stats()["stored_bytes"])

        ids = torch.randint(10, 900, (2, 16), device="cuda")
        with torch.no_grad():
            y1 = model(input_ids=ids, use_cache=False).logits.float()

        with tempfile.TemporaryDirectory() as tmp:
            manifest = save_compressed_checkpoint(model, tmp)
            model2 = load_compressed_checkpoint(tmp, device="cuda")
            acct2 = st.account_model(model2)
            self.assertEqual(acct2["stored_bytes"], acct["stored_bytes"])
            self.assertEqual(acct2["stored_params"], acct["stored_params"])
            with torch.no_grad():
                y2 = model2(input_ids=ids, use_cache=False).logits.float()
            maxdiff = (y1 - y2).abs().max().item()
            self.assertEqual(maxdiff, 0.0, f"reload logit maxdiff {maxdiff}")


    def test_recover_scales_accounting_and_save_reload(self):
        from harness.pipeline import load_compressed_checkpoint, save_compressed_checkpoint
        from harness.interventions import collect_recovery_teacher
        model = self._tiny_model().to("cuda")
        batches = [torch.randint(10, 900, (2, 64), device="cuda") for _ in range(8)]
        teacher = collect_recovery_teacher(model, batches, topk=64)
        st.run_stage(model, batches, "lattice", {
            "method": "rtn",
            "residual": True,
            "include_visual": False,
            "include_embed_tokens": False,
            "include_lm_head": False,
            "min_dim": 16,
        })
        acct_pre = st.account_model(model)
        rep = st.run_stage(model, batches, "recover", {
            "steps": 4, "micro_batch_size": 2, "lr_scales": 3e-3, "lr_norms": 1e-3, "teacher_topk": 64,
        }, context={"recovery_teacher": teacher})
        self.assertNotIn("skipped", rep, rep)
        self.assertEqual(rep["steps_run"], 4)
        acct_post = st.account_model(model)
        self.assertEqual(acct_pre["stored_bytes"], acct_post["stored_bytes"])
        self.assertEqual(acct_pre["stored_params"], acct_post["stored_params"])
        from harness.interventions import LatticeLinear
        for mod in model.modules():
            if isinstance(mod, LatticeLinear):
                self.assertEqual(mod.scales.dtype, torch.float16)
                self.assertFalse(mod.scales.requires_grad)
        ids = torch.randint(10, 900, (2, 16), device="cuda")
        with torch.no_grad():
            y1 = model(input_ids=ids, use_cache=False).logits.float()
        with tempfile.TemporaryDirectory() as tmp:
            save_compressed_checkpoint(model, tmp)
            model2 = load_compressed_checkpoint(tmp, device="cuda")
            with torch.no_grad():
                y2 = model2(input_ids=ids, use_cache=False).logits.float()
            self.assertEqual((y1 - y2).abs().max().item(), 0.0)

    def test_tier_guardrails(self):
        base = {
            "scores_flat": {
                "mmlu_pro": 0.4725,
                "livebench": 0.2375,
                "livebench/coding": 0.2222,
            }
        }
        cand = {
            "mmlu_pro": 0.455,  # -3.7% rel drop -> passes MMLU 5%
            "livebench": 0.15,
            "livebench/coding": 0.13,  # coding -41% rel but -0.092 abs -> passes tier1
        }
        g1 = compute_guardrail(base, cand, tier="tier1")
        self.assertTrue(g1["pass"], g1)
        gm = compute_guardrail(base, cand, tier="mmlu_only")
        self.assertTrue(gm["pass"])
        gs = compute_guardrail(base, cand, tier="strict")
        self.assertFalse(gs["pass"])
        failed_keys = {k for k, v in gs["metrics"].items() if not v["pass"]}
        self.assertIn("livebench", failed_keys)
        self.assertIn("livebench/coding", failed_keys)
        self.assertNotIn("mmlu_pro", failed_keys)
        bad_mmlu = compute_guardrail(base, {**cand, "mmlu_pro": 0.40}, tier="mmlu_only")
        self.assertFalse(bad_mmlu["pass"])


if __name__ == "__main__":
    unittest.main()
