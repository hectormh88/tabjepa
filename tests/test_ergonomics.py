"""Unit tests for TabJEPA production ergonomics (sklearn, weights, multi-task, importances, streaming)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tabjepa import TabJEPAClassifier, TabJEPARegressor


def test_sklearn_pipeline_cv_and_gridsearch():
    X, y = make_classification(
        n_samples=200, n_features=10, n_informative=6, random_state=11
    )
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                TabJEPAClassifier(
                    preset="fast",
                    encoder_size="tiny",
                    pretrain_epochs=4,
                    readout="frozen_mlp",
                    compute_importances=False,
                    random_state=11,
                ),
            ),
        ]
    )
    cloned = clone(pipe)
    scores = cross_val_score(cloned, X, y, cv=2, scoring="accuracy")
    assert scores.shape == (2,)
    assert np.all(np.isfinite(scores))

    gs = GridSearchCV(
        TabJEPAClassifier(
            preset="fast",
            encoder_size="tiny",
            pretrain_epochs=3,
            readout="frozen_mlp",
            compute_importances=False,
            random_state=11,
        ),
        param_grid={"feature_suppression": ["none", "care"]},
        cv=2,
        scoring="accuracy",
    )
    gs.fit(X, y)
    assert gs.best_params_["feature_suppression"] in ("none", "care")
    assert gs.predict(X[:10]).shape == (10,)


def test_class_weight_balanced_and_sample_weight():
    X, y = make_classification(
        n_samples=420,
        n_features=10,
        n_informative=6,
        weights=[0.88, 0.12],
        class_sep=1.5,
        random_state=21,
    )
    clf = TabJEPAClassifier(
        preset="fast",
        encoder_size="tiny",
        pretrain_epochs=6,
        readout="auto",
        class_weight="balanced",
        random_state=21,
    )
    sw = np.ones(320, dtype=np.float32)
    sw[y[:320] == 1] = 1.5
    clf.fit(X[:320], y[:320], sample_weight=sw)
    preds = clf.predict(X[320:])
    bal_acc = balanced_accuracy_score(y[320:], preds)
    assert bal_acc >= 0.65
    assert (preds == 1).sum() >= 3


def test_pretrain_once_multitask_fit_head_and_serialization(tmp_path):
    rng = np.random.default_rng(31)
    X = rng.normal(size=(360, 10)).astype(np.float32)
    # Two distinct downstream targets on the same table
    y_cls = (X[:, 0] + 0.8 * X[:, 1] - 0.6 * X[:, 2] > 0.0).astype(int)
    y_reg = (2.5 * X[:, 0] - 1.5 * X[:, 3] + 0.3 * rng.normal(size=360)).astype(np.float32)

    # 1) Pretrain once with ZERO labels
    base = TabJEPAClassifier(
        preset="fast",
        encoder_size="tiny",
        pretrain_epochs=8,
        readout="lp_ft_skip",
        random_state=31,
    ).pretrain(X[:260])

    assert base.is_pretrained_ is True
    assert base.readout_model_ is None
    assert base.ood_score(X[260:]).shape == (100,)
    diag = base.column_diagnostics(X[260:])
    assert len(diag) == 10
    assert all("predictability" in row and "importance" not in row for row in diag)

    # Pretrained-only checkpoint roundtrip
    pt_path = tmp_path / "pretrained_only.tjepa"
    base.save_model(pt_path)
    loaded_pt = TabJEPAClassifier.load_model(pt_path)
    assert loaded_pt.is_pretrained_ is True
    assert loaded_pt.readout_model_ is None

    # 2) Spawn Classifier + Regressor heads from the SAME pretrained backbone
    clf = loaded_pt.clone_pretrained(TabJEPAClassifier).fit_head(X[:260], y_cls[:260])
    reg = loaded_pt.clone_pretrained(TabJEPARegressor).fit_head(X[:260], y_reg[:260])

    assert (clf.predict(X[260:]) == y_cls[260:]).mean() >= 0.80
    assert r2_score(y_reg[260:], reg.predict(X[260:])) >= 0.70

    # reuse_pretrained=True via .fit() should also skip pretraining
    clf2 = base.clone_pretrained().fit(X[:260], y_cls[:260], reuse_pretrained=True)
    assert (clf2.predict(X[260:]) == y_cls[260:]).mean() >= 0.80


def test_feature_importances_and_column_diagnostics(tmp_path):
    rng = np.random.default_rng(41)
    n = 450
    X_sig = rng.normal(size=(n, 3))
    # Correlated structural column (predictable from X_sig[:, 0]) + 4 pure noise cols
    col_corr = 0.9 * X_sig[:, 0] + 0.1 * rng.normal(size=n)
    X_noise = rng.normal(size=(n, 4))
    X = np.column_stack([X_sig, col_corr, X_noise]).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + 1.2 * X[:, 2] > 0.0).astype(int)

    df = pd.DataFrame(
        X, columns=["sig0", "sig1", "sig2", "corr0", "noise0", "noise1", "noise2", "noise3"]
    )
    clf = TabJEPAClassifier(
        preset="fast",
        encoder_size="tiny",
        pretrain_epochs=10,
        readout="lp_ft_skip",
        random_state=41,
    )
    clf.fit(df.iloc[:350], y[:350])

    imp = clf.feature_importances_
    assert imp is not None
    assert imp.shape == (8,)
    assert np.isclose(imp.sum(), 1.0, atol=1e-4)
    assert (imp >= 0.0).all()
    # Signal columns should dominate noise columns in total importance
    assert float(imp[:3].sum()) > float(imp[4:].sum())

    diag = clf.column_diagnostics(df.iloc[350:])
    assert len(diag) == 8
    assert all("importance" in r and "jepa_pred_error" in r for r in diag)
    assert diag[0]["column"] == "sig0"

    # Persistence through save_model / load_model
    p = tmp_path / "with_imp.tjepa"
    clf.save_model(p)
    reloaded = TabJEPAClassifier.load_model(p)
    assert reloaded.feature_importances_ is not None
    assert np.allclose(reloaded.feature_importances_, imp, atol=1e-6)
    assert list(reloaded.feature_names_in_) == list(df.columns)


def test_vram_streaming_and_edge_case_columns():
    rng = np.random.default_rng(51)
    n = 260
    df = pd.DataFrame(
        {
            "num0": rng.normal(size=n),
            "num1": rng.normal(size=n),
            "const_col": np.full(n, 7.0),
            "all_nan": np.full(n, np.nan),
            "int_cat": rng.integers(0, 4, size=n),  # int64 at train
            "high_card": [f"id_{i % 150}" for i in range(n)],  # >128 cardinality -> freq encoding in X_raw
        }
    )
    y = (df["num0"] - df["num1"] + (df["int_cat"] == 2).astype(float) > 0).astype(int).to_numpy()

    # Force pinned-memory streaming path on CUDA via threshold=0.0
    clf = TabJEPAClassifier(
        preset="fast",
        encoder_size="tiny",
        cat_features=["int_cat", "high_card"],
        pretrain_epochs=4,
        readout="lp_ft_skip",
        vram_stream_threshold_mb=0.0,
        random_state=51,
    )
    clf.fit(df.iloc[:200], y[:200])
    if torch.cuda.is_available():
        assert clf.used_streaming_ is True

    # Simulate Pandas int->float NaN promotion on test categorical column!
    df_test = df.iloc[200:].copy()
    df_test["int_cat"] = df_test["int_cat"].astype(float)
    df_test.iloc[0, df_test.columns.get_loc("int_cat")] = np.nan
    df_test.iloc[1, df_test.columns.get_loc("const_col")] = 999.0  # out-of-range test value on const col

    probs = clf.predict_proba(df_test)
    assert probs.shape == (60, 2)
    assert np.all(np.isfinite(probs))
