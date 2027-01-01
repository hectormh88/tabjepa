"""Unit tests for experimental v0.4 JEPA-centric improvements.

Covers:
  - `no_dropout` (disables nn.Dropout + MultiheadAttention.dropout without altering BN/eval)
  - `compute_representation_health` (amplitude-collapse gating on RankMe)
  - `compute_correlation_blocks` & Correlation-Block Masking (`mask_strategy="corr_block"`)
  - True Joint Semi-Supervised Co-Training (`readout="joint_jepa" / "joint_jepa_skip"`) + roundtrip save/load
  - Unsupervised JEPA Test-Time Adaptation (`adapt()` + `reset_adaptation()`)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from tabjepa import TabJEPAClassifier, TabJEPARegressor
from tabjepa.objectives import compute_correlation_blocks, sample_feature_masks_gpu
from tabjepa.sadl import compute_representation_health, no_dropout


def _make_correlated_data(n: int = 240, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 4)).astype(np.float32)
    # 3 correlated twins per latent factor -> 12 numerical columns
    cols = []
    for k in range(4):
        for _ in range(3):
            cols.append(z[:, k] + 0.08 * rng.normal(size=n).astype(np.float32))
    X = np.stack(cols, axis=1)
    logits = 1.2 * z[:, 0] - 0.9 * z[:, 1] + 0.7 * z[:, 2] * z[:, 3]
    y = (logits > 0).astype(np.int64)
    return X, y


def test_no_dropout_disables_dropout_and_mha_cleanly() -> None:
    class TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.drop = nn.Dropout(0.5)
            self.mha = nn.MultiheadAttention(16, 2, dropout=0.25, batch_first=True)
            self.bn = nn.BatchNorm1d(16)

    m = TinyBlock().train()
    assert m.drop.training is True
    assert m.mha.dropout == pytest.approx(0.25)
    assert m.bn.training is True

    with no_dropout(m):
        assert m.drop.training is False
        assert m.mha.dropout == 0.0
        assert m.bn.training is True  # BN untouched

    assert m.drop.training is True
    assert m.mha.dropout == pytest.approx(0.25)
    assert m.bn.training is True


def test_representation_health_gates_amplitude_collapse() -> None:
    rng = np.random.default_rng(0)
    healthy = rng.normal(0.0, 0.8, size=(128, 6, 32)).astype(np.float32)
    h_stats = compute_representation_health(healthy)
    assert h_stats["amplitude_collapsed"] is False
    assert h_stats["dead_dims_pct"] == pytest.approx(0.0)
    assert h_stats["gated_rankme"] == pytest.approx(h_stats["rankme"])
    assert h_stats["gated_rankme"] > 20.0

    # Micro-amplitude noise: raw RankMe stays high, gated_rankme catches collapse!
    collapsed = rng.normal(0.0, 1e-4, size=(128, 6, 32)).astype(np.float32)
    c_stats = compute_representation_health(collapsed)
    assert c_stats["amplitude_collapsed"] is True
    assert c_stats["dead_dims_pct"] == pytest.approx(1.0)
    assert c_stats["rankme"] > 20.0
    assert c_stats["gated_rankme"] == 0.0


def test_correlation_blocks_group_correlated_twins_and_mask_disjointly() -> None:
    X, _ = _make_correlated_data(n=300, seed=7)
    blk = compute_correlation_blocks(X, list(range(12)), [], target_block_size=3, seed=7)
    assert blk.shape == (12,)
    # Every twin triple (0,1,2), (3,4,5), (6,7,8), (9,10,11) should share one cluster
    for g in range(4):
        assert len(set(blk[3 * g : 3 * g + 3].tolist())) == 1
    assert len(set(blk.tolist())) == 4

    dev = torch.device("cpu")
    gen = torch.Generator(device=dev).manual_seed(0)
    blk_t = torch.from_numpy(blk).long()
    m_enc, m_pred = sample_feature_masks_gpu(
        batch_size=32,
        n_features=12,
        min_ctx=3,
        max_ctx=5,
        min_trgt=3,
        max_trgt=4,
        num_preds=3,
        device=dev,
        rng=gen,
        n_reg_tokens=1,
        block_ids=blk_t,
        block_prob=1.0,
    )
    ctx = m_enc[0]
    assert (ctx[:, 0] == 0).all()  # [REG] always preserved
    for mp in m_pred:
        for row in range(32):
            c_set = set(ctx[row, 1:].tolist())
            t_set = set(mp[row].tolist())
            assert c_set.isdisjoint(t_set)


def test_joint_jepa_cotrain_and_save_load_roundtrip(tmp_path: Path) -> None:
    X, y = _make_correlated_data(n=220, seed=1)
    X_tr, y_tr = X[:100], y[:100]
    X_unlab = X[100:180]
    X_te = X[180:]

    clf = TabJEPAClassifier(
        preset="fast",
        readout="joint_jepa",
        pretrain_epochs=2,
        device="cpu",
        random_state=0,
    )
    clf.fit(X_tr, y_tr, X_unlabeled=X_unlab)
    assert clf.readout_name_ == "joint_jepa"
    p1 = clf.predict_proba(X_te)
    assert p1.shape == (len(X_te), 2)
    assert np.isfinite(p1).all()

    health = clf.representation_health(X_te)
    assert "gated_rankme" in health and "dead_dims_pct" in health

    # Save & load roundtrip parity
    save_p = tmp_path / "joint.tjepa"
    clf.save_model(save_p)
    loaded = TabJEPAClassifier.load_model(save_p, device="cpu")
    p2 = loaded.predict_proba(X_te)
    np.testing.assert_allclose(p1, p2, atol=1e-5)


def test_adapt_tta_and_reset_adaptation() -> None:
    X, y = _make_correlated_data(n=200, seed=2)
    X_tr, y_tr = X[:140], y[:140]
    X_te = X[140:]
    X_shift = X_te * 1.5 + 0.8

    reg = TabJEPARegressor(
        preset="fast",
        readout="joint_jepa",
        pretrain_epochs=2,
        device="cpu",
        random_state=0,
    )
    reg.fit(X_tr, y_tr.astype(np.float32))
    pred_clean_before = reg.predict(X_te)
    pred_shift_before = reg.predict(X_shift)

    # Non-destructive copy via inplace=False
    adapted_copy = reg.adapt(X_shift, steps=5, lr=5e-4, inplace=False)
    assert "jepa_loss_end" in adapted_copy.tta_stats_
    np.testing.assert_allclose(reg.predict(X_te), pred_clean_before, atol=1e-6)
    assert not np.allclose(adapted_copy.predict(X_shift), pred_shift_before)

    # In-place adapt + reset restores exact original predictions
    reg.adapt(X_shift, steps=5, lr=5e-4, inplace=True)
    reg.reset_adaptation()
    np.testing.assert_allclose(reg.predict(X_te), pred_clean_before, atol=1e-6)


def test_mask_strategy_corr_block_api_and_clone() -> None:
    from sklearn.base import clone

    X, y = _make_correlated_data(n=200, seed=3)
    clf = TabJEPAClassifier(
        preset="fast",
        mask_strategy="corr_block",
        use_no_dropout_reg=True,
        readout="joint_jepa_auto",
        jepa_cotrain_weight=0.2,
        pretrain_epochs=2,
        device="cpu",
        random_state=0,
    )
    cloned = clone(clf)
    assert cloned.mask_strategy == "corr_block"
    assert cloned.use_no_dropout_reg is True
    assert cloned.jepa_cotrain_weight == pytest.approx(0.2)
    cloned.fit(X[:160], y[:160])
    assert "mask=corr_block" in cloned.explain_config()
    assert cloned.readout_name_ in ("joint_jepa", "joint_jepa_skip")
    probs = cloned.predict_proba(X[160:])
    assert probs.shape == (40, 2)
    assert np.isfinite(probs).all()


def test_high_cardinality_oof_target_encoding_leak_free_and_roundtrip(tmp_path: Path) -> None:
    from tabjepa.preprocess import TabularPreprocessor

    rng = np.random.default_rng(11)
    n = 450
    # 160 distinct categories (> 128 max_ohe_cardinality), first 80 strongly positive, last 80 negative
    cat_ids = rng.integers(0, 160, size=n)
    cats = np.array([f"id_{i}" for i in cat_ids], dtype=object)
    cats[0] = None  # missing cell
    num1 = rng.normal(size=n).astype(np.float32)
    num2 = rng.normal(size=n).astype(np.float32)
    X_obj = np.column_stack([num1, num2, cats])
    y = ((cat_ids < 80).astype(np.float32) + 0.3 * num1 > 0.5).astype(np.int64)

    pre = TabularPreprocessor(cat_features=[2]).fit(X_obj[:360], y[:360], task_type="binary")
    assert 2 in pre.te_table_
    # High-card col 2 should occupy 2 slots (frequency + 1 standardized target encoding col)
    s, e = pre.ohe_slices_[2]
    assert e - s == 2

    # OOF on train must differ from full-train lookup (leak-free out-of-fold!)
    _, R_tr_oof, _ = pre.transform(X_obj[:360], use_oof=True)
    _, R_tr_full, _ = pre.transform(X_obj[:360], use_oof=False)
    assert not np.allclose(R_tr_oof[:, s + 1], R_tr_full[:, s + 1])

    # Unseen category at test time must cleanly map to finite prior
    X_te = X_obj[360:].copy()
    X_te[0, 2] = "brand_new_unseen_id"
    X_te[1, 2] = None
    _, R_te, M_te = pre.transform(X_te, use_oof=False)
    assert np.isfinite(R_te).all()
    assert M_te[1, 2]

    # End-to-end estimator + .tjepa save/load parity with high-cardinality column
    clf = TabJEPAClassifier(
        preset="fast",
        readout="masked_tabm",
        pretrain_epochs=1,
        cat_features=[2],
        device="cpu",
        random_state=0,
    ).fit(X_obj[:360], y[:360])
    p1 = clf.predict_proba(X_te)
    save_p = tmp_path / "highcard.tjepa"
    clf.save_model(save_p)
    loaded = TabJEPAClassifier.load_model(save_p, device="cpu")
    p2 = loaded.predict_proba(X_te)
    np.testing.assert_allclose(p1, p2, atol=1e-5)


def test_pretrain_clone_fit_head_with_unlabeled_joint_jepa() -> None:
    X, y = _make_correlated_data(n=220, seed=5)
    backbone = TabJEPAClassifier(preset="fast", pretrain_epochs=2, device="cpu", random_state=0).pretrain(
        X[:180]
    )
    h = backbone.representation_health(X[:180])
    assert h["amplitude_collapsed"] is False

    clf = backbone.clone_pretrained()
    clf.readout = "joint_jepa"
    clf.fit_head(X[:80], y[:80], X_unlabeled=X[80:180])
    assert clf.readout_name_ == "joint_jepa"
    assert clf.predict_proba(X[180:]).shape == (40, 2)


def test_load_v03_legacy_checkpoint_backwards_compatible(tmp_path: Path) -> None:
    """Verify a v0.3.0 checkpoint lacking all v0.4 keys loads and predicts identically."""
    X, y = _make_correlated_data(n=180, seed=9)
    clf = TabJEPAClassifier(
        preset="fast",
        readout="masked_tabm",
        pretrain_epochs=1,
        device="cpu",
        random_state=0,
    ).fit(X[:140], y[:140])
    p_orig = clf.predict_proba(X[140:])

    p = tmp_path / "legacy_v03.tjepa"
    clf.save_model(p)
    blob = torch.load(p, map_location="cpu", weights_only=False)
    for k in ("tta_predictor", "tta_tok_mu", "tta_tok_std"):
        blob.pop(k, None)
    for k in ("mask_strategy", "use_no_dropout_reg", "jepa_cotrain_weight"):
        blob["init_params"].pop(k, None)
    for k in (
        "mask_strategy",
        "corr_block_size",
        "corr_block_prob",
        "use_no_dropout_reg",
        "jepa_cotrain_weight",
        "jepa_cotrain_reg_weight",
        "jepa_cotrain_enc_lr",
        "jepa_cotrain_pred_lr",
        "jepa_cotrain_head_lr",
        "jepa_cotrain_num_preds",
    ):
        blob["config"].pop(k, None)
    blob["preprocessor"].pop("te_table_", None)
    torch.save(blob, p)

    loaded = TabJEPAClassifier.load_model(p, device="cpu")
    np.testing.assert_allclose(loaded.predict_proba(X[140:]), p_orig, atol=1e-5)


