"""Unit tests for core TabJEPA PyTorch modules, SADL, objectives, and auto config rules."""

from __future__ import annotations

import torch

from tabjepa.architecture import TabularJEPAEncoder, TabularJEPAPredictor
from tabjepa.config import DatasetProfile, resolve_config
from tabjepa.objectives import (
    CAREHead,
    ContextInfoBottleneckGate,
    FixedTargetAnchorHead,
    sample_feature_masks_gpu,
)
from tabjepa.sadl import SADLRegularizer, VISRegularizer


def test_auto_config_td_phase_law_and_care_rule():
    # Dense numeric table with T/d <= 0.25 (Higgs-like) -> P2B + CARE
    p_higgs = DatasetProfile(
        n_samples=50_000, n_features=28, n_num=28, n_cat=0,
        zero_fraction=0.01, missing_fraction=0.0, task_type="binary", n_classes=2,
    )
    c_hi = resolve_config(p_higgs, preset="auto")
    assert c_hi.d_model == 128
    assert c_hi.visible_weight == 0.5
    assert c_hi.feature_suppression == "care"

    # High-dimensional sparse table T/d > 0.25 (ALOI-like) -> P2A (visible=0) + no CARE
    p_aloi = DatasetProfile(
        n_samples=80_000, n_features=128, n_num=128, n_cat=0,
        zero_fraction=0.72, missing_fraction=0.0, task_type="multiclass", n_classes=1000,
    )
    c_al = resolve_config(p_aloi, preset="auto")
    assert c_al.visible_weight == 0.0
    assert c_al.feature_suppression == "none"
    assert c_al.mlp_hidden == 512


def test_mask_sampler_covers_all_d_features_including_last_column():
    dev = torch.device("cpu")
    rng = torch.Generator(device=dev).manual_seed(0)
    D = 10
    seen_target_tokens = set()
    for _ in range(30):
        m_enc, m_pred = sample_feature_masks_gpu(
            batch_size=16, n_features=D, min_ctx=2, max_ctx=4,
            min_trgt=2, max_trgt=4, num_preds=4, device=dev, rng=rng, n_reg_tokens=1,
        )
        # Token 0 ([REG]) always in context, never in target
        assert (m_enc[0][:, 0] == 0).all()
        for mp in m_pred:
            assert (mp >= 1).all() and (mp <= D).all()
            seen_target_tokens.update(mp.flatten().tolist())
            # Context and target strictly disjoint per row
            for r in range(16):
                assert set(m_enc[0][r].tolist()).isdisjoint(set(mp[r].tolist()))
    # ALL D columns 1..D (including column D!) must be sampled
    assert seen_target_tokens == set(range(1, D + 1))


def test_encoder_predictor_and_sadl_gradients():
    torch.manual_seed(0)
    B, D, d_model = 16, 8, 32
    enc = TabularJEPAEncoder(
        num_indices=[0, 1, 2, 3, 4, 5],
        cardinalities=[(6, 4), (7, 3)],
        d_model=d_model, n_layers=2, n_heads=2, dim_feedforward=64,
    )
    pred = TabularJEPAPredictor(
        n_tokens=enc.n_tokens, d_model=d_model, pred_dim=16, n_layers=2, n_heads=2, dim_feedforward=32
    )
    x = torch.rand(B, D)
    x[:, 6] = torch.randint(0, 4, (B,)).float()
    x[:, 7] = torch.randint(0, 3, (B,)).float()

    z_full, h_full = enc(x, return_h=True)
    assert z_full.shape == (B, D + 1, d_model)
    assert h_full.shape == (B, D + 1, d_model)

    m_enc = torch.tensor([[0, 1, 2, 3]]).expand(B, -1)
    m_prd = torch.tensor([[4, 5, 8]]).expand(B, -1)
    z_hid, z_vis = pred.forward_all(enc(x, masks=[m_enc]), [m_enc], [m_prd])
    assert z_hid.shape == (B, 3, d_model)
    assert z_vis.shape == (B, 4, d_model)

    sadl = SADLRegularizer(demand_weight=0.2, supply_weight=0.05, num_proj=32)
    out = sadl(h_full, z_full)
    assert torch.isfinite(out["loss"])
    assert 0.0 <= float(out["supply_k"]) <= 1.0
    assert 0.0 <= float(out["demand_q"]) <= 1.0
    out["loss"].backward()
    assert enc.tokenizer.num_weight.grad is not None

    # VISReg must produce nonzero gradient even near Z ≈ 0 (non-BN saddle escape)
    z_near_zero = (1e-4 * torch.randn(3, 16, 16)).requires_grad_(True)
    vr = VISRegularizer(num_proj=32, eps=1e-12)
    loss_vr = vr(z_near_zero)
    loss_vr.backward()
    assert z_near_zero.grad.abs().mean().item() > 1e-4


def test_dec2026_objectives_stability():
    torch.manual_seed(0)
    B, D, d_model = 16, 6, 32
    x = torch.rand(B, D)
    x[:, 5] = torch.randint(0, 3, (B,)).float()
    rng = torch.Generator().manual_seed(0)
    m_enc, m_pred = sample_feature_masks_gpu(B, D, 2, 3, 2, 2, 2, torch.device("cpu"), rng)

    z_pred = torch.randn(B * 2, 2, d_model, requires_grad=True)
    care = CAREHead(d_model)
    assert care(z_pred).shape == (B * 2, 2)

    anchor = FixedTargetAnchorHead(d_model, [0, 1, 2, 3, 4], [(5, 3)], n_reg_tokens=1)
    aloss = anchor.compute_loss(z_pred, m_pred, x)
    assert torch.isfinite(aloss)

    cib = ContextInfoBottleneckGate(d_model, target_rate=0.75)
    tok = torch.randn(B, 4, d_model)
    gated, g, rate = cib(tok, training=True)
    assert gated.shape == tok.shape
    assert torch.isfinite(rate) and (g > 0).all() and (g < 1).all()
