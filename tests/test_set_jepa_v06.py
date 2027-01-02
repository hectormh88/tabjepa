"""CPU-only unit tests for 3D Set & Sequence Tabular JEPA (`TabJEPASetRegressor` & `TabJEPASetClassifier`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from tabjepa import (
    BaseTabJEPASet,
    TabJEPASetClassifier,
    TabJEPASetRegressor,
    __version__,
    prepare_relational_set,
)


def _make_unordered_blend_data(
    n: int = 180,
    l_min: int = 2,
    l_max: int = 6,
    seed: int = 0,
    inject_ood_rate: float = 0.0,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray, list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    X_g = rng.normal(0.0, 1.0, size=(n, 3)).astype(np.float32)
    X_c_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    y = np.zeros(n, dtype=np.float32)
    ood_b = np.zeros(n, dtype=np.int64)
    ood_l_list: list[np.ndarray] = []

    for i in range(n):
        L = int(rng.integers(l_min, l_max + 1))
        temp = rng.normal(0.0, 1.0, size=L)
        ph = rng.normal(0.0, 1.0, size=L)
        acid = -0.6 * ph + rng.normal(0.0, 0.35, size=L)
        solids = rng.normal(0.0, 1.0, size=L)
        w = rng.dirichlet(np.ones(L) * 2.0).astype(np.float32)
        lot_ood = np.zeros(L, dtype=np.int64)

        if inject_ood_rate > 0.0 and rng.random() < inject_ood_rate:
            ood_b[i] = 1
            f_idx = int(rng.integers(0, L))
            lot_ood[f_idx] = 1
            ph[f_idx] = 3.6
            acid[f_idx] = 3.8
            temp[f_idx] = 3.5

        c = np.stack([temp, ph, acid, solids, w], axis=1).astype(np.float32)
        # Intra-lot nonlinear coupling: hot & acidic in the SAME lot + global context
        intra = np.maximum(0.0, temp) * np.maximum(0.0, -ph)
        y[i] = float(
            2.0 * np.sum(w * solids)
            + 3.5 * np.sum(w * intra)
            + 1.0 * X_g[i, 0]
            + rng.normal(0.0, 0.15)
        )
        X_c_list.append(c)
        w_list.append(w)
        ood_l_list.append(lot_ood)

    return X_g, X_c_list, w_list, y, ood_b, ood_l_list


def _make_ordered_seq_data(
    n: int = 180,
    l_min: int = 4,
    l_max: int = 8,
    seed: int = 1,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    X_g = rng.normal(0.0, 1.0, size=(n, 2)).astype(np.float32)
    X_c_list: list[np.ndarray] = []
    y = np.zeros(n, dtype=np.float32)

    for i in range(n):
        L = int(rng.integers(l_min, l_max + 1))
        c = rng.normal(0.0, 1.0, size=(L, 4)).astype(np.float32)
        # Strictly order-dependent target: early feature 0 multiplied by late feature 1
        state = 0.0
        for t in range(L):
            state = 0.65 * state + c[t, 0]
        y[i] = float(2.0 * state + 1.5 * c[-1, 1] - 1.5 * c[0, 1] + 0.5 * X_g[i, 0] + rng.normal(0.0, 0.15))
        X_c_list.append(c)
    return X_g, X_c_list, y


def test_version_and_exports() -> None:
    assert __version__ == "0.6.0"
    assert TabJEPASetRegressor is not None
    assert TabJEPASetClassifier is not None
    assert prepare_relational_set is not None


def test_unordered_exact_permutation_invariance_and_extrapolation() -> None:
    X_g, X_c, w_c, y, _, _ = _make_unordered_blend_data(n=150, l_min=2, l_max=5, seed=10)
    reg = TabJEPASetRegressor(
        ordered=False,
        d_model=32,
        n_layers=2,
        n_heads=4,
        tabm_k=8,
        hidden_dim=64,
        epochs=18,
        batch_size=32,
        device="cpu",
        random_state=10,
    )
    reg.fit(X_c[:120], y[:120], X_global=X_g[:120], child_weights=w_c[:120])

    # 1. Exact permutation invariance on test sets
    rng = np.random.default_rng(77)
    X_c_perm, w_c_perm = [], []
    for c_i, w_i in zip(X_c[120:], w_c[120:]):
        p = rng.permutation(len(c_i))
        X_c_perm.append(c_i[p])
        w_c_perm.append(w_i[p])

    p1 = reg.predict(X_c[120:], X_global=X_g[120:], child_weights=w_c[120:])
    p2 = reg.predict(X_c_perm, X_global=X_g[120:], child_weights=w_c_perm)
    assert np.max(np.abs(p1 - p2)) < 1e-4

    # 2. Seamless extrapolation to unseen larger L_test > L_train (L=8..11 vs train L=2..5)
    X_g_ex, X_c_ex, w_ex, y_ex, _, _ = _make_unordered_blend_data(n=30, l_min=8, l_max=11, seed=11)
    y_hat, lo, hi = reg.predict_interval(X_c_ex, X_global=X_g_ex, child_weights=w_ex, alpha=0.10)
    assert y_hat.shape == (30,)
    assert np.all(hi >= y_hat) and np.all(y_hat >= lo)
    assert np.isfinite(y_hat).all()

    # 3. Representation health & explain_config
    health = reg.representation_health(X_c[120:], X_global=X_g[120:], child_weights=w_c[120:])
    assert health["dead_dims_pct"] == 0.0
    assert health["gated_rankme"] > 1.0
    cfg_str = reg.explain_config()
    assert "Unordered Set" in cfg_str


def test_ordered_sequence_sensitivity_and_extrapolation() -> None:
    X_g, X_c, y = _make_ordered_seq_data(n=150, l_min=4, l_max=7, seed=20)
    reg = TabJEPASetRegressor(
        ordered=True,
        d_model=32,
        n_layers=2,
        n_heads=4,
        tabm_k=8,
        hidden_dim=64,
        epochs=20,
        batch_size=32,
        use_summary_skip=True,
        device="cpu",
        random_state=20,
    )
    reg.fit(X_c[:120], y[:120], X_global=X_g[:120])

    # Reversing chronological order must change predictions meaningfully
    p_orig = reg.predict(X_c[120:], X_global=X_g[120:])
    X_c_rev = [c[::-1].copy() for c in X_c[120:]]
    p_rev = reg.predict(X_c_rev, X_global=X_g[120:])
    assert float(np.mean(np.abs(p_orig - p_rev))) > 0.25

    # Extrapolation to unseen longer sequence lengths (L=10..14)
    X_g_ex, X_c_ex, _ = _make_ordered_seq_data(n=25, l_min=10, l_max=14, seed=21)
    p_ex, std_ex = reg.predict(X_c_ex, X_global=X_g_ex, return_std=True)
    assert p_ex.shape == (25,) and std_ex.shape == (25,)
    assert np.isfinite(p_ex).all() and np.all(std_ex >= 0.0)


def test_set_classifier_multiclass_conformal_and_weights() -> None:
    X_g, X_c, w_c, y_cont, _, _ = _make_unordered_blend_data(n=180, l_min=2, l_max=6, seed=30)
    q1, q2 = np.quantile(y_cont, [0.33, 0.66])
    y_cls = np.where(y_cont < q1, "low", np.where(y_cont < q2, "mid", "high"))
    sw = np.linspace(0.5, 1.5, 140).astype(np.float32)

    clf = TabJEPASetClassifier(
        ordered=False,
        d_model=32,
        n_layers=2,
        n_heads=4,
        tabm_k=8,
        hidden_dim=64,
        epochs=16,
        batch_size=32,
        class_weight="balanced",
        device="cpu",
        random_state=30,
    )
    clf.fit(
        X_c[:140],
        y_cls[:140],
        X_global=X_g[:140],
        child_weights=w_c[:140],
        sample_weight=sw,
        X_unlabeled=X_c[140:],
        X_global_unlabeled=X_g[140:],
        child_weights_unlabeled=w_c[140:],
    )
    probs = clf.predict_proba(X_c[140:], X_global=X_g[140:], child_weights=w_c[140:])
    preds = clf.predict(X_c[140:], X_global=X_g[140:], child_weights=w_c[140:])
    unc = clf.predict_uncertainty(X_c[140:], X_global=X_g[140:], child_weights=w_c[140:])
    sets = clf.predict_set(X_c[140:], X_global=X_g[140:], child_weights=w_c[140:], alpha=0.10)

    assert probs.shape == (40, 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    assert set(preds).issubset({"low", "mid", "high"})
    assert unc.shape == (40,) and np.all(unc >= 0.0)
    assert len(sets) == 40 and all(len(s) >= 1 for s in sets)


def test_missing_lot_sensors_and_categorical_columns() -> None:
    rng = np.random.default_rng(40)
    n = 120
    # Mixed numeric + string categorical in BOTH global and child tables!
    X_g = np.empty((n, 2), dtype=object)
    X_g[:, 0] = rng.normal(0.0, 1.0, size=n)
    X_g[:, 1] = rng.choice(["line_A", "line_B", "line_C"], size=n)

    X_c_list = []
    y = np.zeros(n, dtype=np.float32)
    for i in range(n):
        L = int(rng.integers(2, 6))
        c = np.empty((L, 4), dtype=object)
        vals = rng.normal(0.0, 1.0, size=(L, 3)).astype(np.float32)
        cats = rng.choice(["grade1", "grade2", "grade3"], size=L)
        c[:, :3] = vals
        c[:, 3] = cats
        X_c_list.append(c)
        y[i] = float(vals[:, 0].mean() + 0.5 * float(X_g[i, 0]) + (0.8 if X_g[i, 1] == "line_A" else 0.0))

    # Test both zero-shot contextual imputation (missing_robust=False) and ModDrop (missing_robust=True)
    for mr in (False, True):
        reg = TabJEPASetRegressor(
            ordered=False,
            missing_robust=mr,
            d_model=32,
            n_layers=2,
            n_heads=4,
            tabm_k=4,
            hidden_dim=48,
            epochs=12,
            batch_size=32,
            device="cpu",
            random_state=40,
        )
        reg.fit(X_c_list[:95], y[:95], X_global=X_g[:95])

        # Inject 30% NaNs + unseen category strings into test child lots
        X_c_nan = []
        for c in X_c_list[95:]:
            cn = c.copy()
            for r in range(len(cn)):
                if rng.random() < 0.35:
                    cn[r, 0] = np.nan
                if rng.random() < 0.25:
                    cn[r, 3] = "unseen_grade_X"
            X_c_nan.append(cn)

        preds = reg.predict(X_c_nan, X_global=X_g[95:])
        assert preds.shape == (25,)
        assert np.isfinite(preds).all()


def test_zero_label_hybrid_ood_and_lot_localization() -> None:
    X_g_tr, X_c_tr, w_tr, y_tr, _, _ = _make_unordered_blend_data(n=180, l_min=3, l_max=6, seed=50)
    X_g_te, X_c_te, w_te, _, ood_b, ood_l = _make_unordered_blend_data(
        n=100, l_min=3, l_max=6, seed=51, inject_ood_rate=0.50
    )

    reg = TabJEPASetRegressor(
        ordered=False,
        d_model=32,
        n_layers=2,
        n_heads=4,
        tabm_k=4,
        hidden_dim=48,
        epochs=10,
        batch_size=32,
        enable_ood=True,
        ood_epochs=18,
        device="cpu",
        random_state=50,
    )
    reg.fit(X_c_tr, y_tr, X_global=X_g_tr, child_weights=w_tr)
    b_scores, l_scores = reg.ood_score(
        X_c_te, X_global=X_g_te, child_weights=w_te, return_lot_scores=True
    )
    assert b_scores.shape == (100,)
    assert l_scores.shape[0] == 100

    b_auroc = float(roc_auc_score(ood_b, b_scores))
    assert b_auroc > 0.80

    # Faulty lot Top-1 localization strictly inside OOD batches
    hits = []
    for i in np.where(ood_b == 1)[0]:
        L_i = len(ood_l[i])
        hits.append(int(ood_l[i][int(np.argmax(l_scores[i, :L_i]))] == 1))
    assert float(np.mean(hits)) > 0.70


def test_padded_3d_array_no_global_and_serialization_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(60)
    N, L_max, D_c = 100, 6, 4
    X_3d = rng.normal(0.0, 1.0, size=(N, L_max, D_c)).astype(np.float32)
    mask = np.zeros((N, L_max), dtype=bool)
    for i in range(N):
        L_i = int(rng.integers(2, L_max + 1))
        mask[i, :L_i] = True
        X_3d[i, L_i:] = 0.0
    y = np.array([X_3d[i, mask[i], 0].mean() + X_3d[i, mask[i], 1].max() for i in range(N)], dtype=np.float32)

    reg = TabJEPASetRegressor(
        ordered=False,
        d_model=32,
        n_layers=2,
        n_heads=4,
        tabm_k=4,
        hidden_dim=48,
        epochs=10,
        batch_size=32,
        enable_ood=False,
        device="cpu",
        random_state=60,
    )
    # Also verify sklearn clone compliance
    reg_cloned = clone(reg)
    # Fit without X_global (auto-synthesizes batch-size context) + lazy fit_ood
    reg_cloned.fit(X_3d[:80], y[:80], child_mask=mask[:80])
    reg_cloned.fit_ood(X_3d[:80], child_mask=mask[:80], epochs=8)

    p_before = reg_cloned.predict(X_3d[80:], child_mask=mask[80:])
    emb_before = reg_cloned.encode(X_3d[80:], child_mask=mask[80:])
    ood_before = reg_cloned.ood_score(X_3d[80:], child_mask=mask[80:])

    ckpt = tmp_path / "set_model.tjepa"
    reg_cloned.save_model(ckpt)
    loaded = BaseTabJEPASet.load_model(ckpt, device="cpu")
    assert isinstance(loaded, TabJEPASetRegressor)

    p_after = loaded.predict(X_3d[80:], child_mask=mask[80:])
    emb_after = loaded.encode(X_3d[80:], child_mask=mask[80:])
    ood_after = loaded.ood_score(X_3d[80:], child_mask=mask[80:])

    assert np.allclose(p_before, p_after, atol=1e-5)
    assert np.allclose(emb_before, emb_after, atol=1e-5)
    assert np.allclose(ood_before, ood_after, atol=1e-5)


def test_prepare_relational_set_pandas_dataframes() -> None:
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(70)
    n_parents = 90
    parent_rows = []
    child_rows = []
    for pid in range(n_parents):
        amb = float(rng.normal(25.0, 5.0))
        L = int(rng.integers(2, 6))
        ws = rng.dirichlet(np.ones(L))
        temps = rng.normal(60.0, 10.0, size=L)
        phs = rng.normal(5.0, 1.0, size=L)
        target = float(0.4 * amb + np.sum(ws * temps) - 3.0 * np.sum(ws * phs))
        parent_rows.append({"batch_id": f"B{pid}", "ambient_temp": amb, "viscosity": target})
        for step in range(L):
            child_rows.append(
                {
                    "batch_id": f"B{pid}",
                    "step": step,
                    "mass_frac": float(ws[step]),
                    "lot_temp": float(temps[step]),
                    "lot_ph": float(phs[step]),
                }
            )

    parent_df = pd.DataFrame(parent_rows)
    child_df = pd.DataFrame(child_rows)
    X_dict, y = prepare_relational_set(
        parent_df,
        child_df,
        group_col="batch_id",
        target_col="viscosity",
        order_col="step",
        weight_col="mass_frac",
    )
    assert len(X_dict["child"]) == n_parents
    assert y.shape == (n_parents,)

    reg = TabJEPASetRegressor(
        ordered=True,
        d_model=32,
        n_layers=2,
        n_heads=4,
        tabm_k=4,
        hidden_dim=48,
        epochs=10,
        batch_size=32,
        device="cpu",
        random_state=70,
    )
    reg.fit(X_dict, y)
    preds = reg.predict(X_dict)
    assert preds.shape == (n_parents,)
    assert np.isfinite(preds).all()
