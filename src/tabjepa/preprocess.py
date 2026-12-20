"""Leak-free automatic tabular preprocessor for NumPy arrays and pandas DataFrames.

Handles:
  - Automatic detection of numerical vs. categorical columns (with optional manual override)
  - Train-only median/mode imputation + exact missing-cell boolean mask preservation
  - Unknown categorical values safely mapped to a dedicated fallback / mode index
  - Dual output formats:
      * `X_jepa`: MinMax-scaled numericals + integer category indices (for JEPA Tokenizer)
      * `X_raw` : MinMax-scaled numericals + One-Hot categoricals (for RawSkip & Hybrid-XGB)
  - Target encoding for classification (arbitrary class labels) & StandardScaler for regression
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.preprocessing import LabelEncoder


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


class TabularPreprocessor:
    """Fit-on-train preprocessor producing leak-free JEPA and raw-feature representations."""

    def __init__(
        self,
        cat_features: list[int | str] | None = None,
        max_auto_cat_cardinality: int = 50,
        max_ohe_cardinality: int = 128,
    ) -> None:
        self.cat_features_arg = cat_features
        self.max_auto_cat_cardinality = max_auto_cat_cardinality
        self.max_ohe_cardinality = max_ohe_cardinality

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

        # Categorical vocabularies: value -> int id in 0..C-1; unknown -> mode id
        self.cat_vocab_: dict[int, dict[Any, int]] = {}
        self.cat_mode_id_: dict[int, int] = {}
        self.cat_freq_: dict[int, list[float]] = {}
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
                # Try numeric cast for object arrays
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
        # Object / string / categorical column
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

        # Resolve categorical feature indices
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
                self.cardinalities_.append((idx, max(2, len(vocab))))
            else:
                self.num_indices_.append(idx)
                f = col.astype(np.float64)
                valid = f[np.isfinite(f)]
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

        # Build OHE slice layout matching `X_raw` (high-cardinality falls back to 1-col frequency)
        cat_card_map = {c: card for c, card in self.cardinalities_}
        self.ohe_slices_ = []
        cur = 0
        for c in range(self.n_features_in_):
            if c in cat_card_map:
                card = cat_card_map[c]
                w = card if card <= self.max_ohe_cardinality else 1
            else:
                w = 1
            self.ohe_slices_.append((cur, cur + w))
            cur += w
        self.raw_dim_ = cur

        if y is not None:
            self.fit_target(y, task_type=task_type)

        self.is_fitted_ = True
        return self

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

    def transform(self, X: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(X_jepa [N, D], X_raw [N, raw_dim], missing_mask [N, D])`."""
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

        for c in range(D):
            col = cols[c]
            s, e = self.ohe_slices_[c]
            if c in cat_set:
                miss = self._is_missing_col(col, is_cat=True)
                miss_mask[:, c] = miss
                vocab = self.cat_vocab_[c]
                mode_id = self.cat_mode_id_[c]
                ids = np.full(n, mode_id, dtype=np.int64)
                for i in range(n):
                    if not miss[i]:
                        ids[i] = vocab.get(_cat_key(col[i]), mode_id)
                X_jepa[:, c] = ids.astype(np.float32)
                if (e - s) > 1:
                    X_raw[np.arange(n), s + ids] = 1.0
                else:
                    freqs = np.asarray(self.cat_freq_.get(c, [1.0]), dtype=np.float32)
                    X_raw[:, s] = freqs[np.clip(ids, 0, len(freqs) - 1)]
            else:
                f = col.astype(np.float64)
                miss = ~np.isfinite(f)
                miss_mask[:, c] = miss
                f_clean = np.where(miss, self.num_median_raw_[c], f)
                scaled = ((f_clean - self.num_min_[c]) * self.num_scale_[c]).astype(np.float32)
                X_jepa[:, c] = scaled
                X_raw[:, s] = scaled

        return X_jepa, X_raw, miss_mask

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
            "cat_vocab_": self.cat_vocab_,
            "cat_mode_id_": self.cat_mode_id_,
            "cat_freq_": self.cat_freq_,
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
        )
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
        obj.cat_vocab_ = {int(k): dict(v) for k, v in st["cat_vocab_"].items()}
        obj.cat_mode_id_ = {int(k): int(v) for k, v in st["cat_mode_id_"].items()}
        obj.cat_freq_ = {int(k): list(v) for k, v in st.get("cat_freq_", {}).items()}
        obj.ohe_slices_ = [tuple(x) for x in st["ohe_slices_"]]
        obj.raw_dim_ = int(st["raw_dim_"])
        obj.task_type_ = st["task_type_"]
        obj.y_mean_ = float(st["y_mean_"])
        obj.y_std_ = float(st["y_std_"])
        if st["classes_"] is not None:
            le = LabelEncoder()
            le.classes_ = np.asarray(st["classes_"])
            obj.label_encoder_ = le
            obj.classes_ = le.classes_
        return obj
