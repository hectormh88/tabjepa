"""Tests for save_model / load_model exact prediction, OOD, and sparse-search parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification

from tabjepa import TabJEPAClassifier


@pytest.mark.parametrize("readout", ["frozen_mlp", "lp_ft_skip", "hybrid_xgb"])
def test_save_load_exact_parity(tmp_path: Path, readout: str):
    X, y = make_classification(n_samples=200, n_features=8, n_informative=5, random_state=11)
    clf = TabJEPAClassifier(
        preset="fast",
        encoder_size="tiny",
        pretrain_epochs=3,
        readout=readout,
        random_state=11,
    )
    clf.fit(X[:150], y[:150])
    clf.fit_sparse_index(X[:150], code_dim=64, target_sparsity=0.80, epochs=6)

    X_te = X[150:]
    p_before = clf.predict_proba(X_te)
    ood_before = clf.ood_score(X_te)
    idx_before, sim_before = clf.search(X_te[:8], k=4)

    ckpt = tmp_path / f"model_{readout}.tjepa"
    clf.save_model(ckpt)
    loaded = TabJEPAClassifier.load_model(ckpt)

    p_after = loaded.predict_proba(X_te)
    ood_after = loaded.ood_score(X_te)
    idx_after, sim_after = loaded.search(X_te[:8], k=4)

    assert np.allclose(p_before, p_after, atol=1e-4)
    assert np.allclose(ood_before, ood_after, atol=1e-4)
    assert np.array_equal(idx_before, idx_after)
    assert np.allclose(sim_before, sim_after, atol=1e-4)
