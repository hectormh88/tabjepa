"""End-to-end tests for TabJEPAClassifier & TabJEPARegressor API, modes, and sklearn integration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from tabjepa import TabJEPAClassifier, TabJEPARegressor


def _make_binary_df(n: int = 500, seed: int = 0):
    X, y = make_classification(
        n_samples=n,
        n_features=8,
        n_informative=5,
        n_redundant=2,
        class_sep=1.3,
        random_state=seed,
    )
    df = pd.DataFrame(X, columns=[f"num_{i}" for i in range(8)])
    rng = np.random.default_rng(seed)
    df["cat_a"] = rng.choice(["red", "green", "blue"], size=n)
    df["cat_b"] = np.where(X[:, 0] > 0, "high", "low")
    return df, y


def test_classifier_binary_auto_and_explain():
    df, y = _make_binary_df(500, seed=1)
    clf = TabJEPAClassifier(
        preset="fast",
        encoder_size="tiny",
        pretrain_epochs=10,
        readout="auto",
        random_state=1,
    )
    clf.fit(df.iloc[:400], y[:400])
    probs = clf.predict_proba(df.iloc[400:])
    preds = clf.predict(df.iloc[400:])

    assert probs.shape == (100, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    assert preds.shape == (100,)
    assert (preds == y[400:]).mean() >= 0.78

    info = clf.explain_config()
    assert "TabJEPAClassifier" in info
    assert clf.readout_name_ in ("frozen_tabm", "lp_ft_tabm", "lp_ft_tabm_skip")
    assert len(clf.readout_leaderboard_) == 3


def test_classifier_multiclass_string_labels():
    X, y_int = make_classification(
        n_samples=240, n_features=10, n_informative=6, n_classes=4, n_clusters_per_class=1, random_state=2
    )
    labels = np.array(["alpha", "beta", "gamma", "delta"])[y_int]
    clf = TabJEPAClassifier(
        preset="fast",
        encoder_size="tiny",
        pretrain_epochs=4,
        feature_suppression="care",
        readout="lp_ft",
        random_state=2,
    )
    clf.fit(X[:180], labels[:180])
    probs = clf.predict_proba(X[180:])
    preds = clf.predict(X[180:])
    assert probs.shape == (60, 4)
    assert set(preds).issubset({"alpha", "beta", "gamma", "delta"})
    assert (preds == labels[180:]).mean() >= 0.55


def test_regressor_and_hybrid_xgb():
    X, y = make_regression(n_samples=240, n_features=8, n_informative=5, noise=5.0, random_state=3)
    reg = TabJEPARegressor(
        preset="fast",
        encoder_size="tiny",
        pretrain_epochs=4,
        feature_suppression="diff_mask",
        readout="auto",
        include_hybrid_in_auto=True,
        random_state=3,
    )
    reg.fit(X[:180], y[:180])
    preds = reg.predict(X[180:])
    assert preds.shape == (60,)
    assert np.isfinite(preds).all()
    assert "hybrid_xgb" in reg.readout_leaderboard_
    # R^2 well above 0 on informative synthetic regression
    assert reg.score(X[180:], y[180:]) > 0.50


@pytest.mark.parametrize("fs_mode", ["cib", "anchor"])
def test_feature_suppression_modes_run_cleanly(fs_mode: str):
    X, y = make_classification(n_samples=160, n_features=8, n_informative=4, random_state=4)
    clf = TabJEPAClassifier(
        preset="fast",
        encoder_size="tiny",
        pretrain_epochs=3,
        feature_suppression=fs_mode,
        readout="frozen_mlp",
        random_state=4,
    )
    clf.fit(X[:120], y[:120])
    assert clf.predict(X[120:]).shape == (40,)


def test_auto_tune_and_sklearn_cross_val_score():
    X, y = make_classification(n_samples=180, n_features=8, n_informative=5, random_state=5)
    clf = TabJEPAClassifier(
        preset="fast",
        encoder_size="tiny",
        pretrain_epochs=3,
        readout="frozen_mlp",
        random_state=5,
    )
    clf.auto_tune(
        X[:140],
        y[:140],
        candidates=[{"feature_suppression": "none"}, {"feature_suppression": "care"}],
    )
    assert len(clf.auto_tune_history_) == 2
    assert clf.predict(X[140:]).shape == (40,)

    # Verify scikit-learn Pipeline + cross_val_score compatibility
    pipe = Pipeline([("clf", TabJEPAClassifier(preset="fast", encoder_size="tiny", pretrain_epochs=2, readout="frozen_mlp", random_state=0))])
    scores = cross_val_score(pipe, X[:120], y[:120], cv=2)
    assert len(scores) == 2 and all(0.0 <= s <= 1.0 for s in scores)
