"""Comprehensive unit & integration tests for tabjepa v0.2.0 features:
  - Tail-Aware PLE & PLR numerical embeddings
  - SIGReg (LeJEPA) & Var-T-JEPA variational pretraining + NLL OOD
  - TabM BatchEnsemble readouts + HL-Gauss distributional regression
  - Temperature Scaling calibration, epistemic uncertainty, quantiles, and Split Conformal
  - Exact v0.2.0 .tjepa serialization roundtrip parity
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.datasets import make_classification, make_regression

from tabjepa import DatasetProfile, TabJEPAClassifier, TabJEPARegressor
from tabjepa.architecture import HLGaussCodec
from tabjepa.config import resolve_config
from tabjepa.preprocess import fit_tail_aware_ple_bins
from tabjepa.sadl import SIGRegRegularizer


def test_tail_aware_ple_resolves_zero_inflated_columns():
    rng = np.random.default_rng(7)
    n = 2000
    col = np.zeros((n, 1), dtype=np.float32)
    # 90% zeros, 10% wide continuous tail (like Adult capital-gain)
    col[:200, 0] = rng.uniform(100.0, 99999.0, size=200)
    _, _, mask = fit_tail_aware_ple_bins(col, n_bins=32)
    # Standard uniform quantiles collapse to <=4 bins; tail-aware allocates full resolution (>20 bins)
    assert int(mask[0].sum()) >= 20


def test_sigreg_regularizer_gradient_and_finiteness():
    reg = SIGRegRegularizer(num_proj=64, weight=0.5)
    z = (torch.randn(32, 6, 16) * 0.05).requires_grad_(True)  # near-collapsed leaf tensor
    loss = reg(z)
    assert torch.isfinite(loss)
    assert float(loss.item()) > 0.0
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert float(z.grad.abs().sum().item()) > 0.0


def test_v02_auto_config_rules():
    # Compact regression -> PLE + SADL + HL-Gauss
    p_reg = DatasetProfile(10000, 8, 8, 0, 0.0, 0.0, "regression", 1)
    c_reg = resolve_config(p_reg)
    assert c_reg.num_embedding == "ple"
    assert c_reg.anti_collapse == "sadl"
    assert c_reg.regression_loss == "hl_gauss"

    # Wide continuous classification -> PLR + SIGReg + TabM(k=16)
    p_wide = DatasetProfile(50000, 54, 54, 0, 0.0, 0.0, "multiclass", 4)
    c_wide = resolve_config(p_wide)
    assert c_wide.num_embedding == "plr"
    assert c_wide.anti_collapse == "sigreg"
    assert c_wide.tabm_k == 16

    # Compact mixed classification -> PLE + SIGReg
    p_mix = DatasetProfile(30000, 14, 6, 8, 0.1, 0.0, "binary", 2)
    c_mix = resolve_config(p_mix)
    assert c_mix.num_embedding == "ple"
    assert c_mix.anti_collapse == "sigreg"

    # High-class table (1000 classes like ALOI) -> lightweight TabM k=8
    p_1k = DatasetProfile(80000, 128, 128, 0, 0.7, 0.0, "multiclass", 1000)
    c_1k = resolve_config(p_1k)
    assert c_1k.tabm_k == 8


def test_hl_gauss_codec_quantiles_and_monotonicity():
    codec = HLGaussCodec(y_min=-3.0, y_max=3.0, n_bins=51)
    y = torch.tensor([-1.5, 0.0, 2.0])
    tp = codec.target_to_probs(y)
    assert torch.allclose(tp.sum(dim=-1), torch.ones(3), atol=1e-5)
    mean, std = codec.probs_to_mean_std(tp)
    assert torch.allclose(mean, y, atol=0.05)
    assert (std > 0).all()
    qs = codec.probs_to_quantiles(tp, [0.05, 0.50, 0.95])
    assert qs.shape == (3, 3)
    assert (qs[:, 0] <= qs[:, 1] + 1e-5).all()
    assert (qs[:, 1] <= qs[:, 2] + 1e-5).all()


@pytest.mark.parametrize("num_emb", ["ple", "plr"])
@pytest.mark.parametrize("readout", ["frozen_tabm", "lp_ft_tabm", "lp_ft_tabm_skip"])
def test_v02_regressor_hlgauss_uncertainty_quantiles_conformal_and_roundtrip(
    tmp_path: Path, num_emb: str, readout: str
):
    X, y = make_regression(n_samples=320, n_features=10, n_informative=6, noise=8.0, random_state=77)
    reg = TabJEPARegressor(
        preset="fast",
        encoder_size="tiny",
        num_embedding=num_emb,
        anti_collapse="sigreg",
        readout=readout,
        regression_loss="hl_gauss",
        tabm_k=8,
        pretrain_epochs=4,
        random_state=77,
    )
    reg.fit(X[:240], y[:240])
    X_te, y_te = X[240:], y[240:]

    y_pred, y_std = reg.predict(X_te, return_std=True)
    unc = reg.predict_uncertainty(X_te)
    qs = reg.predict_quantiles(X_te, quantiles=(0.05, 0.50, 0.95))
    pt_i, lo, hi = reg.predict_interval(X_te, alpha=0.10)

    assert y_pred.shape == (80,) and np.isfinite(y_pred).all()
    assert y_std.shape == (80,) and (y_std > 0).all()
    assert np.allclose(y_std, unc, atol=1e-5)
    assert qs.shape == (80, 3)
    assert (qs[:, 0] <= qs[:, 1] + 1e-4).all()
    assert (qs[:, 1] <= qs[:, 2] + 1e-4).all()
    assert np.allclose(pt_i, y_pred, atol=1e-5)
    assert (lo < hi).all()
    cov = float(((y_te >= lo) & (y_te <= hi)).mean())
    assert cov >= 0.72  # finite-sample 90% conformal on N_val~36

    # Save / Load exact parity
    ckpt = tmp_path / f"reg_{num_emb}_{readout}.tjepa"
    reg.save_model(ckpt)
    loaded = TabJEPARegressor.load_model(ckpt)
    p2, s2 = loaded.predict(X_te, return_std=True)
    _, lo2, hi2 = loaded.predict_interval(X_te, alpha=0.10)
    qs2 = loaded.predict_quantiles(X_te, quantiles=(0.05, 0.50, 0.95))
    assert np.allclose(y_pred, p2, atol=1e-4)
    assert np.allclose(y_std, s2, atol=1e-4)
    assert np.allclose(lo, lo2, atol=1e-4)
    assert np.allclose(hi, hi2, atol=1e-4)
    assert np.allclose(qs, qs2, atol=1e-4)


def test_v02_classifier_var_tjepa_calibration_conformal_sets_and_roundtrip(tmp_path: Path):
    X, y = make_classification(
        n_samples=340,
        n_features=12,
        n_informative=7,
        n_classes=3,
        n_clusters_per_class=1,
        class_sep=1.3,
        random_state=88,
    )
    labels = np.array(["low", "mid", "high"])[y]
    clf = TabJEPAClassifier(
        preset="fast",
        encoder_size="tiny",
        num_embedding="plr",
        anti_collapse="sadl_sigreg",
        target_loss="variational",
        readout="lp_ft_tabm_skip",
        tabm_k=8,
        calibrate=True,
        pretrain_epochs=4,
        random_state=88,
    )
    clf.fit(X[:260], labels[:260])
    X_te, y_te = X[260:], labels[260:]

    probs = clf.predict_proba(X_te)
    unc = clf.predict_uncertainty(X_te)
    pred_sets = clf.predict_set(X_te, alpha=0.10)
    ood = clf.ood_score(X_te)

    assert probs.shape == (80, 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    assert clf.temperature_ > 0.0
    assert unc.shape == (80,) and (unc >= 0).all()
    assert ood.shape == (80,) and np.isfinite(ood).all()
    assert len(pred_sets) == 80
    assert all(len(s) >= 1 for s in pred_sets)
    cov = float(np.mean([yt in ps for yt, ps in zip(y_te, pred_sets)]))
    assert cov >= 0.72

    ckpt = tmp_path / "var_tjepa_clf.tjepa"
    clf.save_model(ckpt)
    loaded = TabJEPAClassifier.load_model(ckpt)
    assert np.allclose(probs, loaded.predict_proba(X_te), atol=1e-4)
    assert np.allclose(ood, loaded.ood_score(X_te), atol=1e-4)
    sets2 = loaded.predict_set(X_te, alpha=0.10)
    assert all(np.array_equal(a, b) for a, b in zip(pred_sets, sets2))
