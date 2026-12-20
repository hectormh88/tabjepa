"""Unit tests for TabularPreprocessor (NumPy, pandas DataFrames, NaNs, unknown cats)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabjepa.preprocess import TabularPreprocessor


def test_dataframe_mixed_types_nans_and_unknown_categories():
    df_tr = pd.DataFrame(
        {
            "age": [20.0, 30.0, np.nan, 50.0, 40.0],
            "income": [100.0, 200.0, 300.0, np.nan, 500.0],
            "city": ["madrid", "paris", "madrid", None, "berlin"],
            "active": [True, False, True, True, False],
        }
    )
    y_tr = np.array(["no", "yes", "no", "yes", "yes"])

    pre = TabularPreprocessor().fit(df_tr, y_tr, task_type="binary")
    assert pre.n_features_in_ == 4
    assert pre.num_indices_ == [0, 1]
    assert pre.cat_indices_ == [2, 3]
    assert pre.task_type_ == "binary"

    X_j, X_r, miss = pre.transform(df_tr)
    assert X_j.shape == (5, 4)
    assert np.isfinite(X_j).all()
    assert np.isfinite(X_r).all()
    assert miss[2, 0] and miss[3, 1] and miss[3, 2]
    assert not miss[0, 0]

    # Unseen category + NaN at test time
    df_te = pd.DataFrame(
        {
            "age": [np.nan, 35.0],
            "income": [250.0, np.nan],
            "city": ["tokyo_unseen", "paris"],
            "active": [False, True],
        }
    )
    X_j_te, X_r_te, miss_te = pre.transform(df_te)
    assert np.isfinite(X_j_te).all()
    assert np.isfinite(X_r_te).all()
    assert miss_te[0, 0] and miss_te[1, 1]
    # Unseen category safely falls back to training mode id
    assert int(X_j_te[0, 2]) == pre.cat_mode_id_[2]

    # Target round-trip
    yt = pre.transform_target(y_tr)
    assert set(yt.tolist()) == {0.0, 1.0}
    assert np.array_equal(pre.inverse_transform_target(yt), y_tr)

    # State dict round-trip
    pre2 = TabularPreprocessor.from_state_dict(pre.state_dict())
    X_j2, X_r2, miss2 = pre2.transform(df_te)
    assert np.allclose(X_j_te, X_j2)
    assert np.allclose(X_r_te, X_r2)
    assert np.array_equal(miss_te, miss2)


def test_numpy_regression_scaling_roundtrip():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 6)).astype(np.float32)
    y = 10.0 * X[:, 0] + 50.0

    pre = TabularPreprocessor().fit(X, y, task_type="regression")
    y_scaled = pre.transform_target(y)
    assert abs(float(y_scaled.mean())) < 1e-5
    assert abs(float(y_scaled.std()) - 1.0) < 1e-4
    y_back = pre.inverse_transform_target(y_scaled)
    assert np.allclose(y, y_back, atol=1e-4)


def test_feature_count_mismatch_raises():
    X = np.zeros((10, 4), dtype=np.float32)
    pre = TabularPreprocessor().fit(X)
    with pytest.raises(ValueError, match="Expected 4 features"):
        pre.transform(np.zeros((3, 5), dtype=np.float32))
