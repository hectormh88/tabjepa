"""Missing-aware readouts (`masked_tabm`, `masked_auto`, `masked_blend`): no leakage, robustness, serialization."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from tabjepa import TabJEPAClassifier, TabJEPARegressor

FAST = dict(preset="fast", pretrain_epochs=1, compute_importances=False, random_state=0)


def _data(n: int = 700, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Four noisy copies of one signal, two noise columns and one categorical column."""
    r = np.random.default_rng(seed)
    z = r.normal(size=(n, 1))
    X = np.concatenate([z + 0.3 * r.normal(size=(n, 4)), r.normal(size=(n, 2)), r.integers(0, 3, (n, 1))], axis=1)
    return X.astype(np.float32), (z[:, 0] > 0).astype(int)


def _hide(X: np.ndarray, rate: float, seed: int) -> np.ndarray:
    out = X.copy()
    out[np.random.default_rng(seed).random(X.shape) < rate] = np.nan
    return out


@pytest.fixture(scope="module", params=["masked_tabm", "masked_tabm_gentle"])
def clf(request) -> TabJEPAClassifier:
    X, y = _data()
    return TabJEPAClassifier(readout=request.param, cat_features=[6], **FAST).fit(X, y)


def test_accuracy_survives_missing_columns(clf):
    X, y = _data(600, seed=1)
    assert (clf.predict(X) == y).mean() > 0.85
    # The 300 steps of preset="fast" undertrain the gentle profile: 0.72 to 0.91 across seeds and devices.
    floor = 0.65 if clf.readout_name_ == "masked_tabm_gentle" else 0.78
    assert (clf.predict(_hide(X, 0.4, 2)) == y).mean() > floor


def test_hidden_cells_cannot_influence_the_prediction(clf):
    X, _ = _data(64, seed=3)
    model_view, raw, ple, _ = clf._prepare_views(X)
    miss = np.random.default_rng(4).random(model_view.shape) < 0.5
    shuffled = clf._prepare_views(X[::-1].copy())
    swap = [np.where(miss, b, a) for a, b in ((model_view, shuffled[0]),)][0].astype(np.float32)
    ple_swap = ple.copy()
    for c, (s, e) in enumerate(clf.preprocessor_.ple_skip_slices_):
        ple_swap[miss[:, c], s:e] = shuffled[2][miss[:, c], s:e]
    a, _, _ = clf._predict_from_prepared(model_view, raw, ple, miss)
    b, _, _ = clf._predict_from_prepared(swap, raw, ple_swap, miss)
    np.testing.assert_allclose(a, b, atol=1e-6)
    clean, _, _ = clf._predict_from_prepared(model_view, raw, ple, np.zeros_like(miss))
    assert np.abs(clean - a).max() > 1e-3


def test_roundtrip_and_missing_values_at_fit_time(clf, tmp_path):
    X, y = _data(300, seed=5)
    Xn = _hide(X, 0.3, 6)
    p = clf.predict_proba(Xn)
    loaded = TabJEPAClassifier.load_model(clf.save_model(tmp_path / "m.tjepa"))
    np.testing.assert_allclose(p, loaded.predict_proba(Xn), atol=1e-5)
    assert loaded.readout_name_ == clf.readout_name_
    m = TabJEPAClassifier(readout="masked_tabm", cat_features=[6], class_weight="balanced", **FAST).fit(Xn, y)
    assert np.isfinite(m.predict_proba(Xn)).all()


def test_regression_quantiles_and_intervals(tmp_path):
    X, _ = _data(700, seed=7)
    y = 3.0 * X[:, :4].mean(1) + 10.0
    m = TabJEPARegressor(readout="masked_tabm", cat_features=[6], **FAST).fit(X, y)
    assert np.sqrt(np.mean((m.predict(X) - y) ** 2)) < 0.6 * y.std()
    q = m.predict_quantiles(_hide(X, 0.4, 8), quantiles=(0.1, 0.5, 0.9))
    assert (np.diff(q, axis=1) >= 0).all()
    loaded = TabJEPARegressor.load_model(m.save_model(tmp_path / "r.tjepa"))
    np.testing.assert_allclose(m.predict(X), loaded.predict(X), rtol=1e-4)


def test_masked_auto_keeps_the_better_profile():
    X, y = _data(400, seed=11)
    m = TabJEPAClassifier(readout="masked_auto", cat_features=[6], **{**FAST, "pretrain_epochs": 0}).fit(X, y)
    assert set(m.readout_leaderboard_) == {"masked_tabm", "masked_tabm_gentle"}
    assert m.readout_name_ == min(m.readout_leaderboard_, key=m.readout_leaderboard_.get)
    assert (m.predict(X) == y).mean() > 0.85


def test_auto_readout_is_unchanged():
    X, y = _data(300, seed=9)
    m = TabJEPAClassifier(readout="auto", cat_features=[6], **FAST).fit(X, y)
    assert set(m.readout_leaderboard_) == {"frozen_tabm", "lp_ft_tabm", "lp_ft_tabm_skip"}


# ---------------- readout="masked_blend": the network above + XGBoost ----------------


@pytest.fixture(scope="module")
def blend() -> TabJEPAClassifier:
    X, y = _data()
    return TabJEPAClassifier(readout="masked_blend", cat_features=[6], **FAST).fit(X, y)


def test_blend_is_the_weighted_average_of_both_models(blend, monkeypatch):
    X, y = _data(600, seed=1)
    ro = blend.readout_model_
    assert blend.readout_name_ == "masked_blend"
    assert set(blend.readout_leaderboard_) == {"masked_tabm", "masked_tabm_gentle", "masked_blend"}
    assert 0.0 <= ro.weight <= 1.0
    assert (blend.predict(X) == y).mean() > 0.85
    Xn = _hide(X, 0.4, 2)
    assert (blend.predict(Xn) == y).mean() > 0.78
    raw = {}
    for w in (0.0, 0.3, 1.0):
        monkeypatch.setattr(ro, "weight", w)
        raw[w] = blend._predict_full(Xn)[0]
    np.testing.assert_allclose(raw[0.3], 0.7 * raw[0.0] + 0.3 * raw[1.0], atol=1e-6)
    np.testing.assert_allclose(raw[0.3].sum(1), 1.0, atol=1e-5)
    assert np.abs(raw[0.0] - raw[1.0]).max() > 1e-3


def test_blend_ignores_hidden_cells(blend, monkeypatch):
    X, _ = _data(64, seed=3)
    monkeypatch.setattr(blend.readout_model_, "weight", 0.5)
    pre = blend.preprocessor_
    a, b = blend._prepare_views(X), blend._prepare_views(X[::-1].copy())
    miss = np.random.default_rng(4).random(a[0].shape) < 0.5
    model_view = np.where(miss, b[0], a[0]).astype(np.float32)
    raw, ple = a[1].copy(), a[2].copy()
    for c in range(miss.shape[1]):
        for view, other, (s, e) in ((raw, b[1], pre.ohe_slices_[c]), (ple, b[2], pre.ple_skip_slices_[c])):
            view[miss[:, c], s:e] = other[miss[:, c], s:e]
    p, _, _ = blend._predict_from_prepared(a[0], a[1], a[2], miss)
    q, _, _ = blend._predict_from_prepared(model_view, raw, ple, miss)
    np.testing.assert_allclose(p, q, atol=1e-6)


def test_blend_roundtrip_and_fit_head(blend, tmp_path, monkeypatch):
    X, y = _data(300, seed=5)
    Xn = _hide(X, 0.3, 6)
    monkeypatch.setattr(blend.readout_model_, "weight", 0.4)
    loaded = TabJEPAClassifier.load_model(blend.save_model(tmp_path / "b.tjepa"))
    assert (loaded.readout_name_, loaded.readout_model_.weight) == ("masked_blend", 0.4)
    assert loaded.readout_model_.net_name == blend.readout_model_.net_name
    np.testing.assert_allclose(blend.predict_proba(Xn), loaded.predict_proba(Xn), atol=1e-6)
    y3 = np.array(["a", "b", "c"])[np.digitize(X[:, :4].mean(1), [-0.5, 0.5])]
    head = blend.clone_pretrained().fit_head(Xn, y3, sample_weight=np.linspace(0.5, 1.5, len(y3)))
    assert head.readout_name_ == "masked_blend" and head.predict_proba(Xn).shape == (300, 3)
    assert (head.predict(X) == y3).mean() > 0.6


def test_blend_regression_quantiles_follow_the_blended_mean(tmp_path, monkeypatch):
    X, _ = _data(700, seed=7)
    y = 3.0 * X[:, :4].mean(1) + 10.0
    m = TabJEPARegressor(readout="masked_blend", cat_features=[6], **FAST).fit(X, y)
    assert np.sqrt(np.mean((m.predict(X) - y) ** 2)) < 0.4 * y.std()
    Xn, pred, med = _hide(X, 0.4, 8), {}, {}
    for w in (0.2, 1.0):
        monkeypatch.setattr(m.readout_model_, "weight", w)
        q = m.predict_quantiles(Xn, quantiles=(0.1, 0.5, 0.9))
        assert (np.diff(q, axis=1) >= 0).all()
        pred[w], med[w] = m.predict(Xn), q[:, 1]
    np.testing.assert_allclose(med[0.2] - med[1.0], pred[0.2] - pred[1.0], atol=1e-3)
    loaded = TabJEPARegressor.load_model(m.save_model(tmp_path / "r.tjepa"))
    np.testing.assert_allclose(m.predict(Xn), loaded.predict(Xn), rtol=1e-4)
    p, lo, hi = m.predict_interval(X)
    assert ((lo <= p) & (p <= hi)).all()


def test_blend_without_xgboost_fails_before_training(monkeypatch):
    monkeypatch.setitem(sys.modules, "xgboost", None)
    m = TabJEPAClassifier(readout="masked_blend", **FAST)
    with pytest.raises(ImportError, match=r"tabjepa\[xgb\]"):
        m.fit(*_data(200))
    assert not hasattr(m, "preprocessor_")
