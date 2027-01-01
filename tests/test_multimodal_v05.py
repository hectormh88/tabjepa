"""Comprehensive CPU-only unit tests for TabJEPA v0.5.0 Multimodal Tabular + Vision JEPA.

All tests run cleanly with ZERO optional vision dependencies (`pillow`, `torchvision`,
`transformers`, `timm`), validating the full `MM-JEPA v3` engine, precomputed visual token
pipeline, DataFrame `image_col`, missing-modality / MNAR-guarded NaN handling, zero-label
cross-modal OOD, CARAT/SuMi selective TTA, serialization, and scikit-learn compatibility.
"""

from __future__ import annotations

import builtins
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score

from tabjepa import (
    VISION_BACKBONES,
    BaseTabJEPAMultimodal,
    TabJEPAMultimodalClassifier,
    TabJEPAMultimodalRegressor,
    VisionFeatureExtractor,
)
from tabjepa.vision import normalize_precomputed_tokens, resolve_backbone_spec


def _make_multimodal_data(
    n: int = 240,
    d_tab: int = 8,
    n_tok: int = 65,
    vis_dim: int = 32,
    task: str = "binary",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate strongly cross-modally coupled `(X_tab, vis_tokens, y)` synthetic data."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 4)).astype(np.float32)

    W_tab = rng.normal(size=(4, d_tab)).astype(np.float32)
    X_tab = (z @ W_tab + 0.20 * rng.normal(size=(n, d_tab))).astype(np.float32)

    # Spatial visual tokens coupled to shared latent z + spatial patch gradients
    W_vis = rng.normal(size=(4, vis_dim)).astype(np.float32)
    base_v = z @ W_vis  # [n, vis_dim]
    tok_offsets = rng.normal(scale=0.15, size=(1, n_tok, vis_dim)).astype(np.float32)
    vis = (base_v[:, None, :] + tok_offsets + 0.15 * rng.normal(size=(n, n_tok, vis_dim))).astype(
        np.float32
    )
    # Inject a specific spatial patch signal in patch index 5 to test fine spatial cross-attention
    vis[:, min(5, n_tok - 1), :4] += 1.5 * z

    signal = 1.2 * z[:, 0] - 0.9 * z[:, 1] + 0.7 * z[:, 2] * z[:, 3]
    if task == "binary":
        y = (signal > np.median(signal)).astype(np.int64)
    elif task == "multiclass":
        qs = np.quantile(signal, [1 / 3, 2 / 3])
        y = np.digitize(signal, qs).astype(np.int64)
    else:
        y = (2.5 * signal + 10.0 + 0.25 * rng.normal(size=n)).astype(np.float32)
    return X_tab, vis, y


def test_vision_registry_and_token_normalization() -> None:
    assert {"dinov2", "dinov3", "rad-dino", "siglip2"}.issubset(VISION_BACKBONES.keys())
    assert resolve_backbone_spec("dinov2").tta_recommended is True
    assert resolve_backbone_spec("rad-dino").image_size == 518
    assert resolve_backbone_spec("siglip2").tta_recommended is False
    assert resolve_backbone_spec("timm:eva02_base_patch14_224").backend == "timm_auto"
    assert resolve_backbone_spec("custom/my-vit").backend == "hf_auto"

    rng = np.random.default_rng(0)
    # 2D global vectors -> (N, 17, D)
    arr2d = rng.normal(size=(6, 16)).astype(np.float32)
    arr2d[2] = np.nan
    arr2d[4] = 0.0
    toks2d, iv2d = normalize_precomputed_tokens(arr2d)
    assert toks2d.shape == (6, 17, 16)
    assert iv2d.tolist() == [True, True, False, True, False, True]
    assert np.all(toks2d[2] == 0.0)

    # 3D (N, 17, D) and (N, 65, D) preserved directly
    arr17 = rng.normal(size=(4, 17, 24)).astype(np.float32)
    t17, iv17 = normalize_precomputed_tokens(arr17, img_valid=np.array([True, False, True, True]))
    assert t17.shape == (4, 17, 24)
    assert iv17.tolist() == [True, False, True, True]
    assert np.all(t17[1] == 0.0)

    # 3D (N, 1+14*14, D) -> adaptive pooled to (N, 65, D)
    arr197 = rng.normal(size=(3, 197, 16)).astype(np.float32)
    t65, iv65 = normalize_precomputed_tokens(arr197, grid_size=8)
    assert t65.shape == (3, 65, 16)
    assert iv65.all()


def test_vision_missing_deps_actionable_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in {"PIL", "torchvision", "transformers", "timm"}:
            raise ImportError(f"Simulated missing package: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    ext = VisionFeatureExtractor(backbone="dinov2", device="cpu")
    with pytest.raises(ImportError, match='pip install "tabjepa\\[vision\\]"'):
        ext.extract(["nonexistent_sample.jpg"])


def test_multimodal_classifier_binary_and_multiclass_full_api() -> None:
    X, vis, y_bin = _make_multimodal_data(n=200, d_tab=8, n_tok=65, vis_dim=32, task="binary", seed=11)
    y_str = np.where(y_bin == 1, "positive", "negative")
    X_tr, X_te = X[:150], X[150:]
    v_tr, v_te = vis[:150], vis[150:]
    y_tr, y_te = y_str[:150], y_str[150:]

    clf = TabJEPAMultimodalClassifier(
        d_model=32,
        n_layers=2,
        n_heads=4,
        tabm_k=8,
        hidden_dim=64,
        epochs=12,
        batch_size=32,
        class_weight="balanced",
        device="cpu",
        random_state=11,
    )
    sw = np.ones(len(y_tr), dtype=np.float32)
    clf.fit(X_tr, y_tr, images=v_tr, sample_weight=sw)

    probs = clf.predict_proba(X_te, images=v_te)
    preds = clf.predict(X_te, images=v_te)
    unc = clf.predict_uncertainty(X_te, images=v_te)
    sets = clf.predict_set(X_te, images=v_te, alpha=0.10)
    emb = clf.encode(X_te, images=v_te)
    health = clf.representation_health(X_te, images=v_te)

    assert probs.shape == (50, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert set(preds).issubset({"positive", "negative"})
    assert accuracy_score(y_te, preds) >= 0.72
    assert unc.shape == (50,) and np.all(np.isfinite(unc)) and np.all(unc >= 0.0)
    assert len(sets) == 50 and all(len(s) >= 1 for s in sets)
    assert emb.shape[0] == 50 and np.all(np.isfinite(emb))
    assert health["amplitude_collapsed"] is False
    assert "TabJEPAMultimodalClassifier" in clf.explain_config()

    # Multiclass (3 classes)
    Xm, vm, ym = _make_multimodal_data(n=210, d_tab=6, n_tok=17, vis_dim=24, task="multiclass", seed=12)
    clf3 = TabJEPAMultimodalClassifier(
        d_model=32, n_layers=2, n_heads=4, tabm_k=8, hidden_dim=64, epochs=12, batch_size=32, device="cpu", random_state=12
    )
    clf3.fit(Xm[:160], ym[:160], images=vm[:160])
    p3 = clf3.predict_proba(Xm[160:], images=vm[160:])
    assert p3.shape == (50, 3)
    assert np.allclose(p3.sum(axis=1), 1.0, atol=1e-5)
    assert accuracy_score(ym[160:], clf3.predict(Xm[160:], images=vm[160:])) >= 0.65


def test_multimodal_regressor_2d_and_conformal_intervals() -> None:
    X, vis17, y = _make_multimodal_data(n=220, d_tab=8, n_tok=17, vis_dim=24, task="regression", seed=21)
    # Collapse to 2D global vector `(N, 24)` to verify 2D precomputed support
    vis2d = vis17[:, 0, :]
    X_tr, X_te = X[:170], X[170:]
    v_tr, v_te = vis2d[:170], vis2d[170:]
    y_tr, y_te = y[:170], y[170:]

    reg = TabJEPAMultimodalRegressor(
        d_model=32,
        n_layers=2,
        n_heads=4,
        tabm_k=8,
        hidden_dim=64,
        epochs=18,
        batch_size=32,
        device="cpu",
        random_state=21,
    )
    reg.fit(X_tr, y_tr, images=v_tr)
    yp, ysd = reg.predict(X_te, images=v_te, return_std=True)
    yp2, lo, hi = reg.predict_interval(X_te, images=v_te, alpha=0.10)
    unc = reg.predict_uncertainty(X_te, images=v_te)

    assert np.allclose(yp, yp2)
    assert np.allclose(ysd, unc)
    assert np.all(lo <= yp) and np.all(yp <= hi)
    assert r2_score(y_te, yp) >= 0.60


def test_dataframe_image_col_and_semisupervised_unlabeled() -> None:
    pd = pytest.importorskip("pandas")
    X, vis, y = _make_multimodal_data(n=220, d_tab=6, n_tok=17, vis_dim=20, task="binary", seed=33)
    df = pd.DataFrame(X, columns=[f"num_{i}" for i in range(6)])
    df["cat_a"] = np.where(X[:, 0] > 0, "alpha", "beta")
    df["img_vec"] = [vis[i] for i in range(len(X))]

    df_lab = df.iloc[:80].reset_index(drop=True)
    y_lab = y[:80]
    df_unlab = df.iloc[80:170].reset_index(drop=True)
    df_test = df.iloc[170:].reset_index(drop=True)
    y_test = y[170:]

    clf = TabJEPAMultimodalClassifier(
        image_col="img_vec",
        d_model=32,
        n_layers=2,
        n_heads=4,
        tabm_k=8,
        hidden_dim=64,
        epochs=10,
        batch_size=32,
        device="cpu",
        random_state=33,
    )
    clf.fit(df_lab, y_lab, X_unlabeled=df_unlab)
    assert "img_vec" not in list(clf.feature_names_in_)
    assert clf.n_features_in_ == 7

    probs = clf.predict_proba(df_test)
    assert probs.shape == (len(df_test), 2)
    assert np.all(np.isfinite(probs))
    assert accuracy_score(y_test, clf.predict(df_test)) >= 0.65

    # Inference with image_col dropped & images=None -> graceful missing-image SALT imputation
    probs_no_img = clf.predict_proba(df_test.drop(columns=["img_vec"]))
    assert probs_no_img.shape == (len(df_test), 2)
    assert np.all(np.isfinite(probs_no_img))


def test_missing_image_40pct_nan_and_mnar_guard() -> None:
    rng = np.random.default_rng(44)
    X, vis, y = _make_multimodal_data(n=220, d_tab=8, n_tok=17, vis_dim=24, task="regression", seed=44)
    # Column 0 has 50% training NaNs (clinical MNAR -> must NOT be overwritten by Vis->Tab imputation)
    X_tr = X[:170].copy()
    X_tr[rng.random(len(X_tr)) < 0.50, 0] = np.nan
    X_te = X[170:].copy()

    reg = TabJEPAMultimodalRegressor(
        d_model=32, n_layers=2, n_heads=4, tabm_k=8, hidden_dim=64, epochs=15, batch_size=32, device="cpu", random_state=44
    )
    reg.fit(X_tr, y[:170], images=vis[:170])

    # Verify MNAR guard (< 0.25 training missing rate)
    raw_to_tok = reg.net_.encoder.raw_to_tok.cpu().numpy()
    imp_mask = reg.net_.imputable_tab_tok.cpu().numpy()
    assert bool(imp_mask[raw_to_tok[0]]) is False
    assert all(bool(imp_mask[raw_to_tok[c]]) is True for c in range(1, 8))

    # 1) 100% missing images at test time
    p_noimg = reg.predict(X_te, images=vis[170:], img_valid=np.zeros(len(X_te), dtype=bool))
    p_none = reg.predict(X_te, images=None)
    assert np.all(np.isfinite(p_noimg))
    assert np.allclose(p_noimg, p_none, atol=1e-5)

    # 2) 40% random tabular NaNs at test time
    X_te_nan = X_te.copy()
    X_te_nan[rng.random(X_te_nan.shape) < 0.40] = np.nan
    p_nan = reg.predict(X_te_nan, images=vis[170:])
    assert np.all(np.isfinite(p_nan))
    assert r2_score(y[170:], p_nan) > 0.35


def test_zero_label_cross_modal_ood_enable_and_lazy() -> None:
    X, vis, y = _make_multimodal_data(n=260, d_tab=8, n_tok=17, vis_dim=24, task="binary", seed=55)
    X_tr, X_te = X[:200], X[200:]
    v_tr, v_te = vis[:200], vis[200:]
    v_te_swapped = np.roll(v_te, shift=1, axis=0)

    # Lazy OOD: raises helpful RuntimeError before fit_ood()
    clf = TabJEPAMultimodalClassifier(
        d_model=32, n_layers=2, n_heads=4, tabm_k=8, hidden_dim=64, epochs=6, batch_size=32,
        enable_ood=False, device="cpu", random_state=55
    )
    clf.fit(X_tr, y[:200], images=v_tr)
    with pytest.raises(RuntimeError, match="enable_ood=True"):
        clf.ood_score(X_te, images=v_te)

    clf.fit_ood(X_tr, images=v_tr, epochs=18)
    s_clean, t2v_c, v2t_c = clf.ood_score(X_te, images=v_te, return_components=True)
    s_swap = clf.ood_score(X_te, images=v_te_swapped)
    assert t2v_c.shape == v2t_c.shape == s_clean.shape == (60,)

    y_ood = np.concatenate([np.zeros(60), np.ones(60)])
    auc = roc_auc_score(y_ood, np.concatenate([s_clean, s_swap]))
    assert auc >= 0.80, f"Expected strong zero-label cross-modal OOD AUROC, got {auc:.4f}"

    # Direct enable_ood=True during fit()
    clf_e = TabJEPAMultimodalClassifier(
        d_model=32, n_layers=2, n_heads=4, tabm_k=8, hidden_dim=64, epochs=5, batch_size=32,
        enable_ood=True, ood_epochs=22, device="cpu", random_state=56
    )
    clf_e.fit(X_tr, y[:200], images=v_tr)
    auc_e = roc_auc_score(
        y_ood,
        np.concatenate([clf_e.ood_score(X_te, images=v_te), clf_e.ood_score(X_te, images=v_te_swapped)]),
    )
    assert auc_e >= 0.78, f"Expected strong enable_ood=True AUROC, got {auc_e:.4f}"


def test_multimodal_tta_modes_reset_and_siglip2_warning() -> None:
    X, vis, y = _make_multimodal_data(n=200, d_tab=8, n_tok=17, vis_dim=24, task="regression", seed=66)
    X_tr, X_te = X[:150], X[150:]
    v_tr, v_te = vis[:150], vis[150:]
    v_shift = (v_te * 1.65 + 1.15).astype(np.float32)

    reg = TabJEPAMultimodalRegressor(
        vision_backbone="dinov3",
        d_model=32,
        n_layers=2,
        n_heads=4,
        tabm_k=8,
        hidden_dim=64,
        epochs=10,
        batch_size=32,
        device="cpu",
        random_state=66,
    )
    reg.fit(X_tr, y[:150], images=v_tr)
    p_orig = reg.predict(X_te, images=v_shift)

    # inplace=False must leave original model bit-identical
    for mode in ("selective", "align_only", "fixed"):
        adapted = reg.adapt(X_te, images=v_shift, mode=mode, steps=8, inplace=False)
        assert adapted.tta_stats_ is not None
        assert adapted.tta_stats_["n_adapted"] == float(len(X_te))
        assert np.all(np.isfinite(adapted.predict(X_te, images=v_shift)))
    assert np.allclose(reg.predict(X_te, images=v_shift), p_orig, atol=1e-7)

    # inplace=True + reset_adaptation() must restore exact original predictions
    reg.adapt(X_te, images=v_shift, mode="selective", steps=10, inplace=True)
    p_after = reg.predict(X_te, images=v_shift)
    assert not np.allclose(p_after, p_orig, atol=1e-5)
    reg.reset_adaptation()
    assert np.allclose(reg.predict(X_te, images=v_shift), p_orig, atol=1e-7)

    # siglip2 emits clear UserWarning on adapt()
    reg_sig = TabJEPAMultimodalRegressor(
        vision_backbone="siglip2",
        d_model=32,
        n_layers=2,
        n_heads=4,
        tabm_k=8,
        hidden_dim=64,
        epochs=4,
        batch_size=32,
        device="cpu",
        random_state=67,
    )
    reg_sig.fit(X_tr, y[:150], images=v_tr)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reg_sig.adapt(X_te, images=v_shift, steps=4, inplace=False)
    assert any("siglip2" in str(w.message).lower() for w in caught)


def test_multimodal_serialization_and_sklearn_clone(tmp_path: Path) -> None:
    X, vis, y = _make_multimodal_data(n=180, d_tab=6, n_tok=65, vis_dim=24, task="binary", seed=77)
    clf = TabJEPAMultimodalClassifier(
        vision_backbone="rad-dino",
        d_model=32,
        n_layers=2,
        n_heads=4,
        tabm_k=8,
        hidden_dim=64,
        epochs=8,
        batch_size=32,
        enable_ood=True,
        ood_epochs=8,
        device="cpu",
        random_state=77,
    )
    # sklearn clone & get_params compliance
    clf_clone = clone(clf)
    assert clf_clone.get_params() == clf.get_params()

    clf.fit(X[:140], y[:140], images=vis[:140])
    ckpt = tmp_path / "mm_clf.tjepa"
    clf.save_model(ckpt)

    # Auto-dispatch via BaseTabJEPAMultimodal.load_model
    reloaded = BaseTabJEPAMultimodal.load_model(ckpt, device="cpu")
    assert isinstance(reloaded, TabJEPAMultimodalClassifier)
    np.testing.assert_allclose(
        clf.predict_proba(X[140:], images=vis[140:]),
        reloaded.predict_proba(X[140:], images=vis[140:]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        clf.ood_score(X[140:], images=vis[140:]),
        reloaded.ood_score(X[140:], images=vis[140:]),
        atol=1e-6,
    )
    # Reloaded model also supports adapt() and predict_set()
    sets_orig = clf.predict_set(X[140:], images=vis[140:], alpha=0.10)
    sets_load = reloaded.predict_set(X[140:], images=vis[140:], alpha=0.10)
    assert all(np.array_equal(a, b) for a, b in zip(sets_orig, sets_load))
    adapted = reloaded.adapt(X[140:], images=(vis[140:] * 1.4 + 0.5).astype(np.float32), steps=5, inplace=False)
    assert np.all(np.isfinite(adapted.predict_proba(X[140:], images=vis[140:])))

    # Regressor round-trip
    Xr, vr, yr = _make_multimodal_data(n=160, d_tab=6, n_tok=17, vis_dim=16, task="regression", seed=78)
    reg = TabJEPAMultimodalRegressor(
        d_model=32, n_layers=2, n_heads=4, tabm_k=8, hidden_dim=64, epochs=8, batch_size=32, device="cpu", random_state=78
    )
    reg.fit(Xr[:120], yr[:120], images=vr[:120])
    ckpt_r = tmp_path / "mm_reg.tjepa"
    reg.save_model(ckpt_r)
    reg_load = TabJEPAMultimodalRegressor.load_model(ckpt_r, device="cpu")
    np.testing.assert_allclose(
        reg.predict(Xr[120:], images=vr[120:]),
        reg_load.predict(Xr[120:], images=vr[120:]),
        atol=1e-6,
    )
