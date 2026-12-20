"""Tests for TabJEPA's 4 native superpowers: X_unlabeled, Latent NaN Imputation, JEPA-Loc OOD, S²-JEPA Search."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

from tabjepa import TabJEPAClassifier


def _make_correlated_manifold(n: int = 500, d: int = 12, seed: int = 7):
    rng = np.random.default_rng(seed)
    # 4 latent factors drive all 12 correlated columns
    z = rng.normal(size=(n, 4)).astype(np.float32)
    W = rng.normal(size=(4, d)).astype(np.float32)
    X = z @ W + 0.1 * rng.normal(size=(n, d)).astype(np.float32)
    y = ((z[:, 0] * z[:, 1] + 0.5 * z[:, 2]) > 0.0).astype(np.int64)
    return X, y


def test_all_four_superpowers_end_to_end():
    X, y = _make_correlated_manifold(n=520, d=12, seed=7)
    X_lab, y_lab = X[:120], y[:120]
    X_unlab = X[120:420]  # 300 unlabeled rows!
    X_test, y_test = X[420:], y[420:]

    # 1) Semi-supervised fit with X_unlabeled
    clf = TabJEPAClassifier(
        preset="fast",
        encoder_size="tiny",
        pretrain_epochs=25,
        readout="lp_ft_skip",
        missing_strategy="latent",
        random_state=7,
    )
    clf.fit(X_lab, y_lab, X_unlabeled=X_unlab)
    assert clf.profile_.n_samples == len(X_lab) - int(round(len(X_lab) * 0.15)) + len(X_unlab)

    # 2) Missing values at inference time (40% MCAR NaNs, zero retraining!)
    rng = np.random.default_rng(123)
    X_miss = X_test.copy()
    mask = rng.random(X_miss.shape) < 0.40
    X_miss[mask] = np.nan
    probs_miss = clf.predict_proba(X_miss)
    assert probs_miss.shape == (len(X_test), 2)
    assert np.isfinite(probs_miss).all()

    # 3) Zero-label OOD / corruption detection (JEPA-Loc)
    X_ood = X_test.copy()
    X_ood[:, :4] += 4.0  # strong covariate shift on 4 columns
    s_clean = clf.ood_score(X_test)
    s_ood = clf.ood_score(X_ood)
    y_ood = np.concatenate([np.zeros(len(s_clean)), np.ones(len(s_ood))])
    auroc = roc_auc_score(y_ood, np.concatenate([s_clean, s_ood]))
    assert auroc > 0.85, f"Expected strong JEPA-Loc OOD AUROC, got {auroc:.3f}"

    # 4) S²-JEPA Self-Sparsifying embeddings & exact CSR similarity search
    clf.fit_sparse_index(X[:420], code_dim=128, target_sparsity=0.85, epochs=12)
    S_csr = clf.encode(X_test, sparse=True, as_csr=True)
    assert sp.issparse(S_csr)
    assert S_csr.shape == (len(X_test), 128)
    actual_sp = 1.0 - (S_csr.nnz / (S_csr.shape[0] * S_csr.shape[1]))
    assert actual_sp > 0.60, f"Expected sparse S²-JEPA code, got sparsity={actual_sp:.2f}"

    idx, sims = clf.search(X_test[:10], k=5)
    assert idx.shape == (10, 5)
    assert sims.shape == (10, 5)
    # Cosine similarities must be descending per row
    assert np.all(np.diff(sims, axis=1) <= 1e-5)
