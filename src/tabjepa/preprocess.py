"""Leak-free automatic tabular preprocessor for NumPy arrays and pandas DataFrames.

Handles:
  - Automatic detection of numerical vs. categorical columns (with optional manual override)
  - Train-only median/mode imputation + exact missing-cell boolean mask preservation
  - Unknown categorical values safely mapped to a dedicated fallback / mode index
  - Multi-view feature formats:
      * `X_jepa`: MinMax-scaled numericals + integer category indices (base JEPA / PLE format)
      * `X_plr` : Quantile-Normal numericals clipped to `[-5, 5]` + integer cats (PLR format)
      * `X_raw` : MinMax-scaled numericals + One-Hot categoricals (RawSkip & Hybrid-XGB)
      * `X_ple` : Tail-Aware Piecewise Linear numericals + One-Hot categoricals (TabM PLE-Skip)
  - Target encoding for classification (arbitrary class labels) & StandardScaler for regression
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder


def _scale_target_enc(vals: np.ndarray, is_prob: bool) -> np.ndarray:
    if not is_prob:
        return vals
    p = np.clip(vals, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _fit_empirical_bayes_table(
    keys: np.ndarray, y_mat: np.ndarray, n_buckets: int, smooth: float = 10.0
) -> np.ndarray:
    """Compute smoothed empirical-Bayes target means `[n_buckets, out_w]` (last bucket = prior)."""
    prior = y_mat.mean(axis=0)
    cnt = np.bincount(keys, minlength=n_buckets).astype(np.float64)[:, None]
    sums = np.zeros((n_buckets, y_mat.shape[1]), dtype=np.float64)
    np.add.at(sums, keys, y_mat)
    table = (sums + smooth * prior[None, :]) / (cnt + smooth)
    # Last bucket (`n_buckets - 1`) is reserved for unseen categories at inference -> exact prior
    table[-1] = prior
    return table


def _is_dataframe(X: Any) -> bool:
    return hasattr(X, "dtypes") and hasattr(X, "columns") and hasattr(X, "iloc")


def _cat_key(v: Any) -> str:
    """Canonical string key for categorical values (prevents int/float mismatch under NaN promotion)."""
    if isinstance(v, (bool, np.bool_)):
        return "True" if bool(v) else "False"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        if fv.is_integer():
            return str(int(fv))
        return repr(fv)
    return str(v)


def fit_tail_aware_ple_bins(
    X_num: np.ndarray, n_bins: int = 32, mode_threshold: float = 0.15
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit leak-free Tail-Aware Piecewise Linear Encoding (PLE) quantile bins on `[N, n_num]`.

    If a single value (e.g. `0.0` in zero-inflated columns like `capital-gain`) accounts for
    more than `mode_threshold` of finite entries, places an explicit bin edge at the mode and
    allocates full quantile resolution across the non-mode tail so thresholds are never collapsed.

    Returns `(bin_left, bin_inv_width, bin_mask)` each of shape `[n_num, n_bins]` (`float32`).
    """
    n_num = int(X_num.shape[1])
    left = np.zeros((n_num, n_bins), dtype=np.float32)
    inv_w = np.zeros((n_num, n_bins), dtype=np.float32)
    mask = np.zeros((n_num, n_bins), dtype=np.float32)

    qs = np.linspace(0.0, 1.0, n_bins + 1)
    for j in range(n_num):
        col = X_num[:, j].astype(np.float64)
        valid = col[np.isfinite(col)]
        if valid.size < 2:
            edges = np.array([0.0, 1.0], dtype=np.float64)
        else:
            vals_u, cnts_u = np.unique(valid, return_counts=True)
            if vals_u.size <= n_bins + 1:
                edges = vals_u.astype(np.float64)
            else:
                mode_idx = int(cnts_u.argmax())
                mode_frac = float(cnts_u[mode_idx]) / float(valid.size)
                if mode_frac > mode_threshold:
                    mode_val = vals_u[mode_idx]
                    non_mode = valid[valid != mode_val]
                    if non_mode.size >= 2:
                        q_tail = np.quantile(non_mode, np.linspace(0.0, 1.0, n_bins))
                        edges = np.unique(np.concatenate([[mode_val], q_tail]))
                    else:
                        edges = np.unique(np.quantile(valid, qs))
                else:
                    edges = np.unique(np.quantile(valid, qs))
            if edges.size < 2:
                edges = np.array([float(valid[0]), float(valid[0]) + 1.0], dtype=np.float64)

        m = min(n_bins, int(edges.size) - 1)
        widths = np.maximum(edges[1 : m + 1] - edges[:m], 1e-12)
        left[j, :m] = edges[:m].astype(np.float32)
        inv_w[j, :m] = (1.0 / widths).astype(np.float32)
        mask[j, :m] = 1.0
    return left, inv_w, mask


def encode_ple_numpy(
    X_num: np.ndarray,
    bin_left: np.ndarray,
    bin_inv_width: np.ndarray,
    bin_mask: np.ndarray,
) -> np.ndarray:
    """Vectorized NumPy Piecewise Linear Encoding `[N, n_num]` -> `[N, n_num, n_bins]` in `[0, 1]`."""
    z = (X_num[:, :, None] - bin_left[None, :, :]) * bin_inv_width[None, :, :]
    return (np.clip(z, 0.0, 1.0) * bin_mask[None, :, :]).astype(np.float32)


def _fit_quantile_normal(
    X_num: np.ndarray, n_quantiles: int = 1000, subsample: int = 100_000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Fit pure-NumPy leak-free Quantile-Normal lookup tables `[n_num, Q]` + `q_ref [Q]`."""
    n, n_num = X_num.shape
    eff_q = max(2, min(int(n_quantiles), int(n)))
    q_ref = np.linspace(0.0, 1.0, eff_q, dtype=np.float64)

    if n > subsample:
        rng = np.random.default_rng(seed)
        sub = X_num[rng.choice(n, size=subsample, replace=False)]
    else:
        sub = X_num

    q_vals = np.zeros((n_num, eff_q), dtype=np.float32)
    for j in range(n_num):
        col = sub[:, j].astype(np.float64)
        valid = col[np.isfinite(col)]
        if valid.size == 0:
            q_vals[j] = np.linspace(0.0, 1.0, eff_q, dtype=np.float32)
        else:
            q_vals[j] = np.quantile(valid, q_ref).astype(np.float32)
    return q_ref.astype(np.float32), q_vals


def _transform_quantile_normal(
    X_num: np.ndarray, q_ref: np.ndarray, q_vals: np.ndarray, clip_bound: float = 5.0
) -> np.ndarray:
    """Map numerical columns `[N, n_num]` through monotonic Quantile-Normal lookup, clipped to `[-5, 5]`."""
    n, n_num = X_num.shape
    out = np.zeros((n, n_num), dtype=np.float32)
    eps = 1e-7
    q_ref64 = q_ref.astype(np.float64)
    for j in range(n_num):
        qv = q_vals[j].astype(np.float64)
        col = X_num[:, j].astype(np.float64)
        if qv[-1] - qv[0] <= 1e-12:
            out[:, j] = 0.0
            continue
        # Symmetric average of left- and right-interpolated empirical CDF (matches sklearn QuantileTransformer)
        u_lo = np.interp(col, qv, q_ref64)
        u_hi = -np.interp(-col, -qv[::-1], -q_ref64[::-1])
        u = np.clip(0.5 * (u_lo + u_hi), eps, 1.0 - eps)
        out[:, j] = np.clip(norm.ppf(u), -clip_bound, clip_bound).astype(np.float32)
    return out


class TabularPreprocessor:
    """Fit-on-train preprocessor producing leak-free JEPA, PLR, PLE, and raw-feature representations."""

    def __init__(
        self,
        cat_features: list[int | str] | None = None,
        max_auto_cat_cardinality: int = 50,
        max_ohe_cardinality: int = 128,
        ple_n_bins: int = 32,
    ) -> None:
        self.cat_features_arg = cat_features
        self.max_auto_cat_cardinality = max_auto_cat_cardinality
        self.max_ohe_cardinality = max_ohe_cardinality
        self.ple_n_bins = int(ple_n_bins)

        self.is_fitted_: bool = False
        self.feature_names_: list[str] = []
        self.n_features_in_: int = 0
        self.num_indices_: list[int] = []
        self.cat_indices_: list[int] = []
        self.cardinalities_: list[tuple[int, int]] = []  # (col_idx, n_categories)

        # Per-column statistics (fit strictly on training data)
        self.num_min_: dict[int, float] = {}
        self.num_scale_: dict[int, float] = {}
        self.num_median_scaled_: dict[int, float] = {}
        self.num_median_raw_: dict[int, float] = {}

        # v0.2: Tail-Aware PLE bins & Quantile-Normal tables (fit strictly on training numericals)
        self.ple_n_bins_: int = int(ple_n_bins)
        self.ple_left_: np.ndarray | None = None
        self.ple_inv_width_: np.ndarray | None = None
        self.ple_mask_: np.ndarray | None = None
        self.qn_ref_: np.ndarray | None = None
        self.qn_vals_: np.ndarray | None = None
        self.ple_skip_slices_: list[tuple[int, int]] = []
        self.ple_skip_dim_: int = 0

        # Categorical vocabularies: value -> int id in 0..C-1; unknown -> mode id
        self.cat_vocab_: dict[int, dict[Any, int]] = {}
        self.cat_mode_id_: dict[int, int] = {}
        self.cat_freq_: dict[int, list[float]] = {}
        # v0.4: Pure-NumPy out-of-fold empirical-Bayes target encoding for high-cardinality (>128) cols
        self.te_table_: dict[int, np.ndarray] = {}
        self._te_oof_: dict[int, np.ndarray] = {}
        self.ohe_slices_: list[tuple[int, int]] = []
        self.raw_dim_: int = 0

        # Target transformer state
        self.task_type_: str = "binary"
        self.label_encoder_: LabelEncoder | None = None
        self.classes_: np.ndarray | None = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0

    def _extract_columns(self, X: Any) -> tuple[list[np.ndarray], list[str], list[bool]]:
        """Extract list of 1D column arrays, names, and dtype-based categorical hints."""
        if _is_dataframe(X):
            names = [str(c) for c in X.columns]
            cols: list[np.ndarray] = []
            cat_hints: list[bool] = []
            for i in range(X.shape[1]):
                s = X.iloc[:, i]
                dtype = s.dtype
                d_str = str(dtype).lower()
                is_cat_dtype = (
                    d_str in ("object", "category", "string", "str", "bool", "boolean")
                    or "string" in d_str
                    or "category" in d_str
                    or (isinstance(dtype, np.dtype) and dtype.kind in ("O", "U", "S", "b"))
                )
                cols.append(s.to_numpy())
                cat_hints.append(bool(is_cat_dtype))
            return cols, names, cat_hints

        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D tabular input, got shape {arr.shape}")
        n_cols = arr.shape[1]
        names = [f"f{i}" for i in range(n_cols)]
        cols = [arr[:, i] for i in range(n_cols)]
        if arr.dtype == object or arr.dtype.kind in ("U", "S", "b"):
            cat_hints = []
            for col in cols:
                try:
                    _ = col.astype(np.float64)
                    cat_hints.append(False)
                except (ValueError, TypeError):
                    cat_hints.append(True)
        else:
            cat_hints = [False] * n_cols
        return cols, names, cat_hints

    def _is_missing_col(self, col: np.ndarray, is_cat: bool) -> np.ndarray:
        if not is_cat:
            try:
                f = col.astype(np.float64)
                return ~np.isfinite(f)
            except (ValueError, TypeError):
                pass
        mask = np.zeros(len(col), dtype=bool)
        for i, v in enumerate(col):
            if v is None:
                mask[i] = True
            elif isinstance(v, (float, np.floating)) and not np.isfinite(v):
                mask[i] = True
            elif isinstance(v, str) and v.strip() == "":
                mask[i] = True
        return mask

    def fit(self, X: Any, y: Any | None = None, task_type: str = "binary") -> "TabularPreprocessor":
        cols, names, cat_hints = self._extract_columns(X)
        self.feature_names_ = names
        self.n_features_in_ = len(cols)
        self.task_type_ = task_type

        explicit_cat: set[int] = set()
        if self.cat_features_arg is not None:
            name_to_idx = {n: i for i, n in enumerate(names)}
            for item in self.cat_features_arg:
                if isinstance(item, str):
                    if item not in name_to_idx:
                        raise ValueError(f"Categorical column {item!r} not found in columns {names}")
                    explicit_cat.add(name_to_idx[item])
                else:
                    explicit_cat.add(int(item))

        self.num_indices_ = []
        self.cat_indices_ = []
        self.cardinalities_ = []
        self.num_min_.clear()
        self.num_scale_.clear()
        self.num_median_scaled_.clear()
        self.num_median_raw_.clear()
        self.cat_vocab_.clear()
        self.cat_mode_id_.clear()
        self.cat_freq_.clear()
        self.te_table_.clear()
        self._te_oof_.clear()

        scaled_num_cols: list[np.ndarray] = []
        cat_train_keys: dict[int, np.ndarray] = {}

        for idx, col in enumerate(cols):
            is_cat = (idx in explicit_cat) or (self.cat_features_arg is None and cat_hints[idx])
            if is_cat:
                self.cat_indices_.append(idx)
                miss = self._is_missing_col(col, is_cat=True)
                valid_vals = [_cat_key(v) for v, m in zip(col, miss) if not m]
                if not valid_vals:
                    vocab = {"__missing__": 0}
                    mode_id = 0
                    freqs = [1.0, 0.0]
                else:
                    uniq, cnts = np.unique(valid_vals, return_counts=True)
                    vocab = {str(u): i for i, u in enumerate(uniq)}
                    mode_id = int(cnts.argmax())
                    total = float(cnts.sum())
                    freqs = [float(c) / total for c in cnts]
                    if len(freqs) < 2:
                        freqs.append(0.0)
                self.cat_vocab_[idx] = vocab
                self.cat_mode_id_[idx] = mode_id
                self.cat_freq_[idx] = freqs
                card = max(2, len(vocab))
                self.cardinalities_.append((idx, card))
                if card > self.max_ohe_cardinality:
                    # Save integer keys (0..card-1 known, card = missing) for high-card OOF target encoding
                    k_arr = np.full(len(col), card, dtype=np.int64)
                    for i, (v, is_m) in enumerate(zip(col, miss)):
                        if not is_m:
                            k_arr[i] = vocab.get(_cat_key(v), card + 1)
                    cat_train_keys[idx] = k_arr
            else:
                self.num_indices_.append(idx)
                f = col.astype(np.float64)
                miss = ~np.isfinite(f)
                valid = f[~miss]
                if valid.size == 0:
                    cmin, cmax, cmed = 0.0, 1.0, 0.0
                else:
                    cmin = float(np.min(valid))
                    cmax = float(np.max(valid))
                    cmed = float(np.median(valid))
                span = cmax - cmin
                scale = 1.0 / span if span > 1e-12 else 0.0
                self.num_min_[idx] = cmin
                self.num_scale_[idx] = scale
                self.num_median_raw_[idx] = cmed
                self.num_median_scaled_[idx] = float((cmed - cmin) * scale) if span > 1e-12 else 0.0
                f_clean = np.where(miss, cmed, f)
                scaled_num_cols.append(((f_clean - cmin) * scale).astype(np.float32))

        # Fit v0.2 Tail-Aware PLE bins & Quantile-Normal tables strictly on training numericals
        n_rows_fit = len(cols[0]) if cols else 0
        eff_bins = 16 if len(self.num_indices_) > 64 else int(self.ple_n_bins)
        eff_bins = max(4, min(eff_bins, max(4, n_rows_fit // 20)))
        self.ple_n_bins_ = eff_bins
        if scaled_num_cols:
            X_num_s = np.stack(scaled_num_cols, axis=1).astype(np.float32)
            self.ple_left_, self.ple_inv_width_, self.ple_mask_ = fit_tail_aware_ple_bins(
                X_num_s, n_bins=eff_bins
            )
            self.qn_ref_, self.qn_vals_ = _fit_quantile_normal(X_num_s, n_quantiles=1000)
        else:
            self.ple_left_ = None
            self.ple_inv_width_ = None
            self.ple_mask_ = None
            self.qn_ref_ = None
            self.qn_vals_ = None

        if y is not None:
            self.fit_target(y, task_type=task_type)

        # v0.4: Fit leak-free 5-fold out-of-fold empirical-Bayes target encoding for high-cardinality (>128) cols
        if y is not None and len(cat_train_keys) > 0 and n_rows_fit >= 10:
            y_enc = self.transform_target(y)
            n_cls = len(self.classes_) if self.classes_ is not None else 1
            if self.task_type_ == "regression":
                y_mat = y_enc.astype(np.float64)[:, None]
                is_prob = False
            elif self.task_type_ == "binary":
                y_mat = y_enc.astype(np.float64)[:, None]
                is_prob = True
            elif n_cls <= 16:
                y_mat = np.eye(n_cls, dtype=np.float64)[y_enc.astype(np.int64)]
                is_prob = True
            else:
                y_mat = None
                is_prob = False

            if y_mat is not None:
                n_splits = min(5, n_rows_fit)
                kf = KFold(n_splits=n_splits, shuffle=True, random_state=0)
                splits = list(kf.split(np.arange(n_rows_fit)))
                cat_card_lookup = {c: card for c, card in self.cardinalities_}
                for c, k_arr in cat_train_keys.items():
                    card = cat_card_lookup[c]
                    n_buckets = card + 2  # 0..card-1 known, card=missing, card+1=unseen prior
                    oof_raw = np.zeros((n_rows_fit, y_mat.shape[1]), dtype=np.float64)
                    for tr_f, va_f in splits:
                        tbl_f = _fit_empirical_bayes_table(
                            k_arr[tr_f], y_mat[tr_f], n_buckets=n_buckets, smooth=10.0
                        )
                        oof_raw[va_f] = tbl_f[k_arr[va_f]]
                    oof_sc = _scale_target_enc(oof_raw, is_prob)
                    mu = oof_sc.mean(axis=0)
                    sd = oof_sc.std(axis=0) + 1e-6
                    self._te_oof_[c] = ((oof_sc - mu) / sd).astype(np.float32)

                    full_tbl = _fit_empirical_bayes_table(
                        k_arr, y_mat, n_buckets=n_buckets, smooth=10.0
                    )
                    full_sc = _scale_target_enc(full_tbl, is_prob)
                    self.te_table_[c] = ((full_sc - mu) / sd).astype(np.float32)

        # Build OHE slice layout matching `X_raw` (high-cardinality uses frequency + optional target encoding)
        cat_card_map = {c: card for c, card in self.cardinalities_}
        self.ohe_slices_ = []
        self.ple_skip_slices_ = []
        cur = 0
        cur_ple = 0
        for c in range(self.n_features_in_):
            if c in cat_card_map:
                card = cat_card_map[c]
                if card <= self.max_ohe_cardinality:
                    w = card
                else:
                    w = 1 + (int(self.te_table_[c].shape[1]) if c in self.te_table_ else 0)
                self.ohe_slices_.append((cur, cur + w))
                self.ple_skip_slices_.append((cur_ple, cur_ple + w))
                cur += w
                cur_ple += w
            else:
                self.ohe_slices_.append((cur, cur + 1))
                self.ple_skip_slices_.append((cur_ple, cur_ple + eff_bins))
                cur += 1
                cur_ple += eff_bins
        self.raw_dim_ = cur
        self.ple_skip_dim_ = cur_ple

        self.is_fitted_ = True
        return self

    def ple_bins_tuple(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if self.ple_left_ is None or self.ple_inv_width_ is None or self.ple_mask_ is None:
            return None
        return (self.ple_left_, self.ple_inv_width_, self.ple_mask_)

    def fit_target(self, y: Any, task_type: str) -> None:
        self.task_type_ = task_type
        y_arr = np.asarray(y).reshape(-1)
        if task_type == "regression":
            yf = y_arr.astype(np.float64)
            self.y_mean_ = float(np.mean(yf))
            std = float(np.std(yf))
            self.y_std_ = std if std > 1e-12 else 1.0
            self.label_encoder_ = None
            self.classes_ = None
        else:
            le = LabelEncoder()
            le.fit(y_arr)
            self.label_encoder_ = le
            self.classes_ = le.classes_
            self.task_type_ = "binary" if len(le.classes_) == 2 else "multiclass"

    def transform_target(self, y: Any) -> np.ndarray:
        y_arr = np.asarray(y).reshape(-1)
        if self.task_type_ == "regression":
            return ((y_arr.astype(np.float64) - self.y_mean_) / self.y_std_).astype(np.float32)
        assert self.label_encoder_ is not None
        enc = self.label_encoder_.transform(y_arr)
        if self.task_type_ == "binary":
            return enc.astype(np.float32)
        return enc.astype(np.int64)

    def inverse_transform_target(self, y_pred: np.ndarray) -> np.ndarray:
        if self.task_type_ == "regression":
            return (y_pred.astype(np.float64) * self.y_std_ + self.y_mean_).astype(np.float32)
        assert self.label_encoder_ is not None
        return self.label_encoder_.inverse_transform(y_pred.astype(np.int64))

    def transform(
        self, X: Any, *, use_oof: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(X_jepa [N, D], X_raw [N, raw_dim], missing_mask [N, D])`.

        Pass `use_oof=True` only on the training split during `fit()` so high-cardinality
        (>128) target encodings use leak-free out-of-fold values rather than full-train means.
        """
        if not self.is_fitted_:
            raise RuntimeError("TabularPreprocessor must be fitted before transform().")
        cols, _, _ = self._extract_columns(X)
        if len(cols) != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {len(cols)}."
            )
        n = len(cols[0]) if cols else 0
        D = self.n_features_in_

        X_jepa = np.zeros((n, D), dtype=np.float32)
        X_raw = np.zeros((n, self.raw_dim_), dtype=np.float32)
        miss_mask = np.zeros((n, D), dtype=bool)
        cat_set = set(self.cat_indices_)
        cat_card_map = {c: card for c, card in self.cardinalities_}

        for c in range(D):
            col = cols[c]
            s, e = self.ohe_slices_[c]
            if c in cat_set:
                miss = self._is_missing_col(col, is_cat=True)
                miss_mask[:, c] = miss
                vocab = self.cat_vocab_[c]
                mode_id = self.cat_mode_id_[c]
                card = cat_card_map[c]
                ids = np.full(n, mode_id, dtype=np.int64)
                te_keys = np.full(n, card, dtype=np.int64) if c in self.te_table_ else None
                for i in range(n):
                    if not miss[i]:
                        key = _cat_key(col[i])
                        vid = vocab.get(key, -1)
                        if vid >= 0:
                            ids[i] = vid
                            if te_keys is not None:
                                te_keys[i] = vid
                        elif te_keys is not None:
                            te_keys[i] = card + 1  # unseen category -> smoothed global prior
                X_jepa[:, c] = ids.astype(np.float32)
                if card <= self.max_ohe_cardinality and (e - s) == card:
                    X_raw[np.arange(n), s + ids] = 1.0
                else:
                    freqs = np.asarray(self.cat_freq_.get(c, [1.0]), dtype=np.float32)
                    X_raw[:, s] = freqs[np.clip(ids, 0, len(freqs) - 1)]
                    if c in self.te_table_ and (e - s) > 1:
                        if use_oof and c in self._te_oof_ and len(self._te_oof_[c]) == n:
                            X_raw[:, s + 1 : e] = self._te_oof_[c]
                        else:
                            assert te_keys is not None
                            X_raw[:, s + 1 : e] = self.te_table_[c][te_keys]
            else:
                f = col.astype(np.float64)
                miss = ~np.isfinite(f)
                miss_mask[:, c] = miss
                f_clean = np.where(miss, self.num_median_raw_[c], f)
                scaled = ((f_clean - self.num_min_[c]) * self.num_scale_[c]).astype(np.float32)
                X_jepa[:, c] = scaled
                X_raw[:, s] = scaled

        return X_jepa, X_raw, miss_mask

    def transform_for_model(self, X_jepa: np.ndarray, num_embedding: str) -> np.ndarray:
        """Apply Quantile-Normal scaling to numerical columns when `num_embedding='plr'`."""
        if (
            num_embedding != "plr"
            or not self.num_indices_
            or self.qn_ref_ is None
            or self.qn_vals_ is None
        ):
            return X_jepa
        out = X_jepa.copy()
        out[:, self.num_indices_] = _transform_quantile_normal(
            X_jepa[:, self.num_indices_], self.qn_ref_, self.qn_vals_
        )
        return out

    def transform_ple_skip(self, X_jepa: np.ndarray, X_raw: np.ndarray) -> np.ndarray:
        """Build column-ordered `[TailAwarePLE(num) | OHE(cat)]` array matching `ple_skip_slices_`."""
        n = len(X_jepa)
        if self.ple_left_ is None or self.ple_inv_width_ is None or self.ple_mask_ is None:
            return X_raw
        out = np.zeros((n, self.ple_skip_dim_), dtype=np.float32)
        ple_all = encode_ple_numpy(
            X_jepa[:, self.num_indices_], self.ple_left_, self.ple_inv_width_, self.ple_mask_
        )  # [N, n_num, n_bins]
        num_pos = {c: i for i, c in enumerate(self.num_indices_)}
        for c in range(self.n_features_in_):
            ps, pe = self.ple_skip_slices_[c]
            if c in num_pos:
                out[:, ps:pe] = ple_all[:, num_pos[c], :]
            else:
                rs, re = self.ohe_slices_[c]
                out[:, ps:pe] = X_raw[:, rs:re]
        return out

    def token_maps(self, n_reg_tokens: int = 1) -> tuple[list[int], dict[int, int]]:
        """Map Tokenizer positions <-> raw column indices (`0..n_reg-1` are [REG] tokens)."""
        tok_to_raw = [-1] * n_reg_tokens + list(self.num_indices_) + list(self.cat_indices_)
        raw_to_tok = {raw_c: tok_i for tok_i, raw_c in enumerate(tok_to_raw) if raw_c >= 0}
        return tok_to_raw, raw_to_tok

    def state_dict(self) -> dict[str, Any]:
        return {
            "cat_features_arg": self.cat_features_arg,
            "max_auto_cat_cardinality": self.max_auto_cat_cardinality,
            "max_ohe_cardinality": self.max_ohe_cardinality,
            "ple_n_bins": self.ple_n_bins,
            "ple_n_bins_": self.ple_n_bins_,
            "is_fitted_": self.is_fitted_,
            "feature_names_": self.feature_names_,
            "n_features_in_": self.n_features_in_,
            "num_indices_": self.num_indices_,
            "cat_indices_": self.cat_indices_,
            "cardinalities_": self.cardinalities_,
            "num_min_": self.num_min_,
            "num_scale_": self.num_scale_,
            "num_median_scaled_": self.num_median_scaled_,
            "num_median_raw_": self.num_median_raw_,
            "ple_left_": self.ple_left_,
            "ple_inv_width_": self.ple_inv_width_,
            "ple_mask_": self.ple_mask_,
            "qn_ref_": self.qn_ref_,
            "qn_vals_": self.qn_vals_,
            "ple_skip_slices_": self.ple_skip_slices_,
            "ple_skip_dim_": self.ple_skip_dim_,
            "cat_vocab_": self.cat_vocab_,
            "cat_mode_id_": self.cat_mode_id_,
            "cat_freq_": self.cat_freq_,
            "te_table_": self.te_table_,
            "ohe_slices_": self.ohe_slices_,
            "raw_dim_": self.raw_dim_,
            "task_type_": self.task_type_,
            "classes_": self.classes_.tolist() if self.classes_ is not None else None,
            "y_mean_": self.y_mean_,
            "y_std_": self.y_std_,
        }

    @classmethod
    def from_state_dict(cls, st: dict[str, Any]) -> "TabularPreprocessor":
        obj = cls(
            cat_features=st["cat_features_arg"],
            max_auto_cat_cardinality=st["max_auto_cat_cardinality"],
            max_ohe_cardinality=st.get("max_ohe_cardinality", 128),
            ple_n_bins=st.get("ple_n_bins", 32),
        )
        obj.ple_n_bins_ = int(st.get("ple_n_bins_", obj.ple_n_bins))
        obj.is_fitted_ = st["is_fitted_"]
        obj.feature_names_ = st["feature_names_"]
        obj.n_features_in_ = st["n_features_in_"]
        obj.num_indices_ = st["num_indices_"]
        obj.cat_indices_ = st["cat_indices_"]
        obj.cardinalities_ = [tuple(x) for x in st["cardinalities_"]]
        obj.num_min_ = {int(k): float(v) for k, v in st["num_min_"].items()}
        obj.num_scale_ = {int(k): float(v) for k, v in st["num_scale_"].items()}
        obj.num_median_scaled_ = {int(k): float(v) for k, v in st["num_median_scaled_"].items()}
        obj.num_median_raw_ = {int(k): float(v) for k, v in st["num_median_raw_"].items()}
        obj.ple_left_ = st.get("ple_left_")
        obj.ple_inv_width_ = st.get("ple_inv_width_")
        obj.ple_mask_ = st.get("ple_mask_")
        obj.qn_ref_ = st.get("qn_ref_")
        obj.qn_vals_ = st.get("qn_vals_")
        obj.ohe_slices_ = [tuple(x) for x in st["ohe_slices_"]]
        obj.raw_dim_ = int(st["raw_dim_"])
        obj.ple_skip_slices_ = [
            tuple(x) for x in st.get("ple_skip_slices_", obj.ohe_slices_)
        ]
        obj.ple_skip_dim_ = int(st.get("ple_skip_dim_", obj.raw_dim_))
        obj.cat_vocab_ = {int(k): dict(v) for k, v in st["cat_vocab_"].items()}
        obj.cat_mode_id_ = {int(k): int(v) for k, v in st["cat_mode_id_"].items()}
        obj.cat_freq_ = {int(k): list(v) for k, v in st.get("cat_freq_", {}).items()}
        obj.te_table_ = {
            int(k): np.asarray(v, dtype=np.float32)
            for k, v in st.get("te_table_", {}).items()
        }
        obj._te_oof_ = {}
        obj.task_type_ = st["task_type_"]
        obj.y_mean_ = float(st["y_mean_"])
        obj.y_std_ = float(st["y_std_"])
        if st["classes_"] is not None:
            le = LabelEncoder()
            le.classes_ = np.asarray(st["classes_"])
            obj.label_encoder_ = le
            obj.classes_ = le.classes_
        return obj
