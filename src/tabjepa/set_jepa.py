"""3D Set and Sequence Tabular JEPA engine (`Set-TabJEPA` / `Seq-TabJEPA`).

Handles hierarchical / 1-to-many tabular data natively without flattening:
each sample `i` combines optional global parent features `X_global[i]` (`D_g`)
with a variable-length collection of child records `X_child[i]` (`L_i x D_c`),
such as industrial lots blended into a batch, chemical mixture components,
historical transactions/races per entity, or multi-stage sensor trajectories.

Key architectural mechanisms:
  - Train-fitted NaN-aware Quantile PLE + mixed numeric/categorical preprocessing
    for both parent (`X_global`) and variable-length child (`X_child`) tables.
  - Magnitude-preserving per-lot nonlinear `LotTokenizer` (no destructive final
    LayerNorm before weighted/PNA pooling, preserving physical contribution scales).
  - Regime-aware `LayerScale` residual gating (`0.05` unordered DeepSets prior;
    `0.50` ordered temporal mixing) + per-head learnable log-weight attention bias
    `beta_h * log(w_j * L_i)` when blending weights/fractions are provided.
  - Exact permutation invariance when `ordered=False`; length-extrapolating
    continuous positional/recency encoding + unidirectional causal GRU when `ordered=True`.
  - Principal Neighborhood Aggregation (`PNA`: `[mean, std, max, min]` + optional
    `wmean` / `h_last`) + optional `LightRDL`-style gated summary context skip + `TabMHead`.
  - Live from-scratch 3D JEPA co-training: unrecoverable 65% contiguous block-feature
    masking (masked-only loss), permutation-invariant subset / contiguous future +
    delta-latent prediction (`MTS-JEPA`), `SIGReg` inside `no_dropout`, and lightweight
    masked-cell auxiliary head enabling zero-shot contextual missing-sensor imputation.
  - Universal Zero-Label Hybrid OOD (`Contextual JEPA + Leave-One-Lot-Out + Future
    Forecasting + SIGReg Latent Mahalanobis`) detecting marginal single-lot faults,
    contextual cross-lot mismatches, and sequential order violations while localizing
    individual faulty child records.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tabjepa.preprocess import _is_dataframe
from tabjepa.sadl import SIGRegRegularizer, no_dropout

# ---------------------------------------------------------------------------
# Data Contract & Flexible Input Normalization (Ragged Lists, 3D Arrays, Dicts)
# ---------------------------------------------------------------------------

@dataclass
class SetBatchArrays:
    """Normalized padded 3D tabular arrays ready for preprocessing."""

    X_global: np.ndarray  # (N, D_g) object/float32 raw table
    X_child: np.ndarray  # (N, L_max, D_c) object/float32 raw padded table
    child_mask: np.ndarray  # (N, L_max) bool (True = valid child)
    child_pos: np.ndarray  # (N, L_max) float32 in [0, 1]
    child_weights: np.ndarray | None = None  # (N, L_max) float32 normalized per row
    global_feature_names: list[str] | None = None
    child_feature_names: list[str] | None = None


def _df_or_2d_to_array(obj: Any) -> tuple[np.ndarray, list[str] | None]:
    if _is_dataframe(obj):
        return obj.to_numpy(), [str(c) for c in obj.columns]
    arr = np.asarray(obj)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array or DataFrame, got shape {arr.shape}.")
    return arr, None


def _as_numeric_2d_or_object(arr: np.ndarray) -> np.ndarray:
    if np.issubdtype(arr.dtype, np.number):
        return arr.astype(np.float32, copy=False)
    return arr.astype(object, copy=False)


def normalize_set_inputs(
    X: Any,
    *,
    X_global: Any | None = None,
    child_mask: Any | None = None,
    child_weights: Any | None = None,
    child_pos: Any | None = None,
) -> SetBatchArrays:
    """Accept ragged lists of `(L_i, D_c)` arrays/DataFrames, 3D `(N, L, D_c)` arrays,
    `(X_global, X_child)` tuples, or dict bundles `{"global": ..., "child": ...}`.
    """
    X_c_raw = X
    X_g_raw = X_global
    mask_raw = child_mask
    weights_raw = child_weights
    pos_raw = child_pos

    if isinstance(X, dict):
        if "child" not in X:
            raise ValueError("Dict input for 3D set estimator must contain key 'child'.")
        X_c_raw = X["child"]
        if X_g_raw is None:
            X_g_raw = X.get("global")
        if mask_raw is None:
            mask_raw = X.get("mask")
        if weights_raw is None:
            weights_raw = X.get("weights")
        if pos_raw is None:
            pos_raw = X.get("pos")
    elif isinstance(X, tuple) and len(X) == 2 and X_g_raw is None:
        # Distinguish (X_global, X_child) tuple from a 2-sample ragged list of 2D arrays
        a0, a1 = X
        is_global_child_pair = (
            (_is_dataframe(a0) and (isinstance(a1, list) or (isinstance(a1, np.ndarray) and a1.ndim == 3)))
            or (
                isinstance(a0, np.ndarray)
                and a0.ndim == 2
                and (isinstance(a1, list) or (isinstance(a1, np.ndarray) and a1.ndim == 3))
            )
        )
        if is_global_child_pair:
            X_g_raw, X_c_raw = a0, a1

    child_names: list[str] | None = None
    global_names: list[str] | None = None

    # Parse X_child (either 3D ndarray/Tensor OR list/sequence of 2D arrays/DataFrames)
    if isinstance(X_c_raw, torch.Tensor):
        X_c_raw = X_c_raw.detach().cpu().numpy()

    if isinstance(X_c_raw, np.ndarray) and X_c_raw.ndim == 3:
        n_samples, l_max, d_child = X_c_raw.shape
        X_child_pad = _as_numeric_2d_or_object(X_c_raw)
        if mask_raw is not None:
            mask = np.asarray(mask_raw, dtype=bool)
            if mask.shape != (n_samples, l_max):
                raise ValueError(f"child_mask shape {mask.shape} != {(n_samples, l_max)}.")
        else:
            mask = np.ones((n_samples, l_max), dtype=bool)
        if pos_raw is not None:
            pos = np.asarray(pos_raw, dtype=np.float32)
        else:
            pos = np.zeros((n_samples, l_max), dtype=np.float32)
            for i in range(n_samples):
                L_i = int(mask[i].sum())
                if L_i == 1:
                    pos[i, mask[i]] = 1.0
                elif L_i > 1:
                    pos[i, mask[i]] = np.linspace(0.0, 1.0, L_i, dtype=np.float32)
        weights: np.ndarray | None = None
        if weights_raw is not None:
            w_arr = np.asarray(weights_raw, dtype=np.float32)
            if w_arr.shape != (n_samples, l_max):
                raise ValueError(f"child_weights shape {w_arr.shape} != {(n_samples, l_max)}.")
            weights = np.zeros((n_samples, l_max), dtype=np.float32)
            for i in range(n_samples):
                m_i = mask[i]
                wi = np.where(np.isfinite(w_arr[i, m_i]), np.maximum(w_arr[i, m_i], 0.0), 0.0)
                s = float(wi.sum())
                L_i = int(m_i.sum())
                weights[i, m_i] = (wi / s) if s > 0 else (1.0 / max(L_i, 1))
    elif isinstance(X_c_raw, (list, tuple)):
        if len(X_c_raw) == 0:
            raise ValueError("X_child cannot be empty.")
        n_samples = len(X_c_raw)
        parsed: list[np.ndarray] = []
        any_obj = False
        for item in X_c_raw:
            arr_i, names_i = _df_or_2d_to_array(item)
            if child_names is None and names_i is not None:
                child_names = names_i
            if arr_i.shape[0] < 1:
                raise ValueError("Every sample in X_child must contain at least 1 child row.")
            if not np.issubdtype(arr_i.dtype, np.number):
                any_obj = True
            parsed.append(arr_i)
        d_child = parsed[0].shape[1]
        for idx, p in enumerate(parsed):
            if p.shape[1] != d_child:
                raise ValueError(
                    f"All child matrices must have the same number of columns; "
                    f"sample 0 has {d_child}, sample {idx} has {p.shape[1]}."
                )
        l_max = max(p.shape[0] for p in parsed)
        dtype = object if any_obj else np.float32
        X_child_pad = np.zeros((n_samples, l_max, d_child), dtype=dtype)
        mask = np.zeros((n_samples, l_max), dtype=bool)
        pos = np.zeros((n_samples, l_max), dtype=np.float32)

        for i, p in enumerate(parsed):
            L_i = p.shape[0]
            X_child_pad[i, :L_i] = p if any_obj else p.astype(np.float32, copy=False)
            mask[i, :L_i] = True
            if pos_raw is not None:
                pi = np.asarray(pos_raw[i], dtype=np.float32)
                if len(pi) != L_i:
                    raise ValueError(f"child_pos[{i}] length {len(pi)} != {L_i}.")
                p_min, p_max = float(np.min(pi)), float(np.max(pi))
                pos[i, :L_i] = ((pi - p_min) / (p_max - p_min)) if p_max > p_min else np.ones(L_i, dtype=np.float32)
            elif L_i == 1:
                pos[i, 0] = 1.0
            else:
                pos[i, :L_i] = np.linspace(0.0, 1.0, L_i, dtype=np.float32)

        weights = None
        if weights_raw is not None:
            weights = np.zeros((n_samples, l_max), dtype=np.float32)
            for i in range(n_samples):
                L_i = int(mask[i].sum())
                wi = np.asarray(weights_raw[i], dtype=np.float32)
                if len(wi) != L_i:
                    raise ValueError(f"child_weights[{i}] length {len(wi)} != {L_i}.")
                wi = np.where(np.isfinite(wi), np.maximum(wi, 0.0), 0.0)
                s = float(wi.sum())
                weights[i, :L_i] = (wi / s) if s > 0 else (1.0 / max(L_i, 1))
    else:
        raise TypeError(
            "X_child must be a list of 2D arrays/DataFrames of shape (L_i, D_c), "
            "a 3D NumPy array of shape (N, L_max, D_c), or a dict {'global': ..., 'child': ...}."
        )

    # Parse optional X_global (if omitted, synthesize minimal batch-size context [log1p(L_i)])
    if X_g_raw is None:
        lengths = np.log1p(mask.sum(axis=1, keepdims=True).astype(np.float32))
        X_global_arr = lengths
        global_names = ["_log_n_children"]
    else:
        if isinstance(X_g_raw, torch.Tensor):
            X_g_raw = X_g_raw.detach().cpu().numpy()
        X_global_arr, global_names = _df_or_2d_to_array(X_g_raw)
        X_global_arr = _as_numeric_2d_or_object(X_global_arr)
        if X_global_arr.shape[0] != n_samples:
            raise ValueError(
                f"X_global has {X_global_arr.shape[0]} rows, but X_child has {n_samples} samples."
            )

    return SetBatchArrays(
        X_global=X_global_arr,
        X_child=X_child_pad,
        child_mask=mask,
        child_pos=pos,
        child_weights=weights,
        global_feature_names=global_names,
        child_feature_names=child_names,
    )


def prepare_relational_set(
    parent_df: Any,
    child_df: Any,
    group_col: str,
    *,
    target_col: str | None = None,
    order_col: str | None = None,
    weight_col: str | None = None,
    drop_order_col: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], np.ndarray]:
    """Convert relational parent & child pandas DataFrames (1-to-many) into a `TabJEPASet*` dict.

    Parameters
    ----------
    parent_df : pandas.DataFrame
        One row per parent entity (e.g., industrial batch, mixture, patient, engine).
    child_df : pandas.DataFrame
        Variable number of child rows per parent linked by `group_col`.
    group_col : str
        Shared key column linking `parent_df` and `child_df`.
    target_col : str, optional
        If provided, extracts and removes `target_col` from `parent_df` and returns `(X_dict, y)`.
    order_col : str, optional
        If provided, sorts each parent's child rows ascending by `order_col` and computes
        normalized chronological positions `pos` in `[0, 1]`.
    weight_col : str, optional
        If provided, extracts normalized mixing weights per parent (`weights`, summing to 1)
        while also retaining `weight_col` as a child feature.
    drop_order_col : bool, default=False
        Whether to drop `order_col` from child features after sorting.
    """
    if not (_is_dataframe(parent_df) and _is_dataframe(child_df)):
        raise TypeError("prepare_relational_set requires pandas DataFrames for parent_df and child_df.")

    if group_col not in parent_df.columns or group_col not in child_df.columns:
        raise ValueError(f"group_col={group_col!r} must exist in both parent_df and child_df.")

    y_out: np.ndarray | None = None
    p_cols = [c for c in parent_df.columns if c != group_col]
    if target_col is not None:
        if target_col not in parent_df.columns:
            raise ValueError(f"target_col={target_col!r} not found in parent_df.")
        y_out = parent_df[target_col].to_numpy()
        p_cols = [c for c in p_cols if c != target_col]

    c_drop = {group_col}
    if drop_order_col and order_col is not None:
        c_drop.add(order_col)
    c_cols = [c for c in child_df.columns if c not in c_drop]

    grouped = {k: g for k, g in child_df.groupby(group_col, sort=False)}
    child_list: list[Any] = []
    weights_list: list[np.ndarray] | None = [] if weight_col is not None else None
    pos_list: list[np.ndarray] | None = [] if order_col is not None else None

    for key in parent_df[group_col].tolist():
        if key not in grouped:
            raise ValueError(f"Parent key {key!r} has zero matching rows in child_df.")
        grp = grouped[key]
        if order_col is not None:
            grp = grp.sort_values(order_col, kind="mergesort")
            if pos_list is not None:
                o_vals = grp[order_col]
                if hasattr(o_vals.dtype, "kind") and o_vals.dtype.kind in ("M", "m"):
                    num_o = o_vals.astype("int64").to_numpy(dtype=np.float64)
                else:
                    num_o = o_vals.to_numpy(dtype=np.float64)
                pos_list.append(num_o.astype(np.float32))
        if weights_list is not None and weight_col is not None:
            weights_list.append(grp[weight_col].to_numpy(dtype=np.float32))
        child_list.append(grp[c_cols])

    X_dict: dict[str, Any] = {
        "global": parent_df[p_cols].reset_index(drop=True) if len(p_cols) > 0 else None,
        "child": child_list,
    }
    if weights_list is not None:
        X_dict["weights"] = weights_list
    if pos_list is not None:
        X_dict["pos"] = pos_list

    if y_out is not None:
        return X_dict, y_out
    return X_dict


# ---------------------------------------------------------------------------
# Mixed Numeric/Categorical + NaN-Aware PLE Preprocessor & Summary Features
# ---------------------------------------------------------------------------

def _is_missing_scalar(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, (float, np.floating)):
        return bool(not np.isfinite(v))
    if isinstance(v, str):
        return v == "" or v.lower() == "nan"
    try:
        return bool(v != v)
    except Exception:
        return False


def _fit_table_numeric_codec(arr_2d: np.ndarray) -> dict[str, Any]:
    """Fit pure-NumPy mixed numeric/categorical -> float32 table codec on 2D training rows."""
    n_rows, n_cols = arr_2d.shape
    is_cat: list[bool] = []
    cat_maps: list[dict[str, float] | None] = []
    col_means = np.zeros(n_cols, dtype=np.float32)
    col_stds = np.ones(n_cols, dtype=np.float32)
    out_num = np.full((n_rows, n_cols), np.nan, dtype=np.float32)

    for j in range(n_cols):
        col = arr_2d[:, j]
        if np.issubdtype(arr_2d.dtype, np.number):
            vals = col.astype(np.float32, copy=False)
            vals = np.where(np.isfinite(vals), vals, np.nan)
            is_cat.append(False)
            cat_maps.append(None)
            out_num[:, j] = vals
        else:
            # Try parsing as float first; fall back to frequency-rank encoding for strings/categories
            parsed = np.full(n_rows, np.nan, dtype=np.float32)
            non_miss_str: list[str] = []
            parse_ok = True
            for i in range(n_rows):
                v = col[i]
                if _is_missing_scalar(v):
                    continue
                if parse_ok:
                    try:
                        fv = float(v)
                        parsed[i] = fv if math.isfinite(fv) else np.nan
                    except (TypeError, ValueError):
                        parse_ok = False
                if not parse_ok:
                    non_miss_str.append(str(v))
            if parse_ok:
                is_cat.append(False)
                cat_maps.append(None)
                out_num[:, j] = parsed
            else:
                # Re-collect all non-missing strings cleanly
                counts: dict[str, int] = {}
                for i in range(n_rows):
                    v = col[i]
                    if not _is_missing_scalar(v):
                        s = str(v)
                        counts[s] = counts.get(s, 0) + 1
                # Deterministic frequency-ordered rank in [-1, 1] + log-freq stability
                ordered_cats = sorted(counts.keys(), key=lambda k: (-counts[k], k))
                denom = max(len(ordered_cats) - 1, 1)
                cmap = {k: float(idx) / denom for idx, k in enumerate(ordered_cats)}
                is_cat.append(True)
                cat_maps.append(cmap)
                for i in range(n_rows):
                    v = col[i]
                    if not _is_missing_scalar(v):
                        out_num[i, j] = cmap.get(str(v), -0.25)

        fin = out_num[np.isfinite(out_num[:, j]), j]
        if fin.size > 0:
            mu = float(np.mean(fin))
            sd = float(np.std(fin))
            col_means[j] = mu
            col_stds[j] = sd if sd > 1e-6 else 1.0
        else:
            col_means[j] = 0.0
            col_stds[j] = 1.0

    return {
        "n_cols": n_cols,
        "is_cat": is_cat,
        "cat_maps": cat_maps,
        "means": col_means,
        "stds": col_stds,
        "_fit_num": out_num,
    }


def _apply_table_numeric_codec(arr_2d: np.ndarray, codec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw 2D array into `(float32_raw_with_nan, missing_bool)` using fitted codec."""
    n_rows, n_cols = arr_2d.shape
    if n_cols != codec["n_cols"]:
        raise ValueError(f"Expected {codec['n_cols']} features, got {n_cols}.")
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
    is_cat = codec["is_cat"]
    cat_maps = codec["cat_maps"]

    if np.issubdtype(arr_2d.dtype, np.number) and not any(is_cat):
        out = arr_2d.astype(np.float32, copy=True)
        out[~np.isfinite(out)] = np.nan
        return out, ~np.isfinite(out)

    for j in range(n_cols):
        col = arr_2d[:, j]
        if not is_cat[j]:
            if np.issubdtype(arr_2d.dtype, np.number):
                v = col.astype(np.float32, copy=False)
                out[:, j] = np.where(np.isfinite(v), v, np.nan)
            else:
                for i in range(n_rows):
                    v = col[i]
                    if _is_missing_scalar(v):
                        continue
                    try:
                        fv = float(v)
                        if math.isfinite(fv):
                            out[i, j] = fv
                    except (TypeError, ValueError):
                        pass
        else:
            cmap = cat_maps[j] or {}
            for i in range(n_rows):
                v = col[i]
                if not _is_missing_scalar(v):
                    out[i, j] = cmap.get(str(v), -0.25)

    return out, ~np.isfinite(out)


def _fit_ple_bins(X: np.ndarray, n_bins: int = 16) -> np.ndarray:
    """Compute quantile bin edges `(D, n_bins + 1)` strictly on training data."""
    D = X.shape[1]
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.zeros((D, n_bins + 1), dtype=np.float32)
    for j in range(D):
        col = X[:, j]
        col = col[np.isfinite(col)]
        if len(col) < 2 or float(np.std(col)) < 1e-8:
            c0 = float(col[0]) if len(col) > 0 else 0.0
            edges[j] = np.linspace(c0 - 1.0, c0 + 1.0, n_bins + 1, dtype=np.float32)
        else:
            e = np.quantile(col, qs).astype(np.float32)
            for b in range(1, n_bins + 1):
                if e[b] <= e[b - 1]:
                    e[b] = e[b - 1] + 1e-4
            edges[j] = e
    return edges


def _apply_ple_torch(x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    lo = edges[:, :-1]
    hi = edges[:, 1:]
    denom = (hi - lo).clamp_min(1e-5)
    return ((x.unsqueeze(-1) - lo) / denom).clamp(0.0, 1.0)


def compute_compact_summaries(
    X_child_raw: np.ndarray,
    child_mask: np.ndarray,
    child_weights: np.ndarray | None,
    ordered: bool,
) -> np.ndarray:
    """Compute NaN-safe row-wise child summaries (`LightRDL` hybrid summary skip)."""
    N, _, D_c = X_child_raw.shape
    has_w = child_weights is not None
    n_stats = 4 + (1 if has_w else 0) + (2 if ordered else 0)
    out = np.zeros((N, n_stats * D_c + 1), dtype=np.float32)

    for i in range(N):
        m_i = child_mask[i]
        valid = X_child_raw[i, m_i]
        L_i = valid.shape[0]
        out[i, -1] = float(np.log1p(L_i))
        if L_i == 0:
            continue

        fin = np.isfinite(valid)
        safe = np.where(fin, valid, 0.0)
        cnt = np.maximum(fin.sum(axis=0), 1).astype(np.float32)
        any_fin = fin.any(axis=0)

        mean_v = np.where(any_fin, safe.sum(axis=0) / cnt, 0.0)
        var_v = np.where(any_fin & (cnt > 1), ((safe - mean_v) ** 2 * fin).sum(axis=0) / cnt, 0.0)
        std_v = np.sqrt(np.maximum(var_v, 0.0))
        min_v = np.where(any_fin, np.where(fin, valid, np.inf).min(axis=0), 0.0)
        max_v = np.where(any_fin, np.where(fin, valid, -np.inf).max(axis=0), 0.0)
        chunks = [mean_v, std_v, min_v, max_v]

        if has_w and child_weights is not None:
            w = child_weights[i, m_i]
            w_mat = w[:, None] * fin.astype(np.float32)
            w_den = np.maximum(w_mat.sum(axis=0), 1e-8)
            wmean_v = np.where(any_fin, (safe * w_mat).sum(axis=0) / w_den, mean_v)
            chunks.append(wmean_v)

        if ordered:
            idx = np.arange(L_i, dtype=np.float32)
            rw = np.exp((idx - (L_i - 1)) / max(2.0, L_i / 4.0))
            rw_mat = rw[:, None] * fin.astype(np.float32)
            rw_den = np.maximum(rw_mat.sum(axis=0), 1e-8)
            rmean_v = np.where(any_fin, (safe * rw_mat).sum(axis=0) / rw_den, mean_v)
            first_v = np.zeros(D_c, dtype=np.float32)
            last_v = np.zeros(D_c, dtype=np.float32)
            for j in range(D_c):
                f_idx = np.where(fin[:, j])[0]
                if len(f_idx) > 0:
                    first_v[j] = valid[f_idx[0], j]
                    last_v[j] = valid[f_idx[-1], j]
            chunks.extend([rmean_v, last_v - first_v])

        out[i, : n_stats * D_c] = np.concatenate(chunks, axis=0)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class SetTabularPreprocessor:
    """Train-fitted NaN-aware mixed-type + PLE preprocessor for 3D Set/Sequence tabular data."""

    def __init__(self, *, ordered: bool = False, n_bins: int = 16, task: str = "regression") -> None:
        self.ordered = ordered
        self.n_bins = n_bins
        self.task = task

        self.g_codec_: dict[str, Any] = {}
        self.c_codec_: dict[str, Any] = {}
        self.g_edges_: np.ndarray = np.zeros((1, n_bins + 1), dtype=np.float32)
        self.c_edges_: np.ndarray = np.zeros((1, n_bins + 1), dtype=np.float32)
        self.s_mean_: np.ndarray = np.zeros(1, dtype=np.float32)
        self.s_std_: np.ndarray = np.ones(1, dtype=np.float32)
        self.d_global_: int = 0
        self.d_child_: int = 0
        self.d_summary_: int = 0
        self.has_weights_: bool = False

        # Target stats (regression or classification)
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.classes_: np.ndarray | None = None
        self.n_classes_: int = 1

    def fit(self, batch: SetBatchArrays, y: np.ndarray | None = None) -> "SetTabularPreprocessor":
        self.has_weights_ = batch.child_weights is not None
        g_codec = _fit_table_numeric_codec(batch.X_global)
        g_raw = g_codec.pop("_fit_num")
        g_s = np.clip(
            (np.where(np.isfinite(g_raw), g_raw, g_codec["means"]) - g_codec["means"]) / g_codec["stds"],
            -10.0,
            10.0,
        ).astype(np.float32)
        self.g_codec_ = g_codec
        self.g_edges_ = _fit_ple_bins(g_s, n_bins=self.n_bins)
        self.d_global_ = int(g_codec["n_cols"])

        # Fit child codec strictly on valid (unpadded) child rows
        N, L, Dc = batch.X_child.shape
        valid_flat = batch.X_child[batch.child_mask]
        c_codec = _fit_table_numeric_codec(valid_flat)
        c_valid_raw = c_codec.pop("_fit_num")
        c_valid_s = np.clip(
            (np.where(np.isfinite(c_valid_raw), c_valid_raw, c_codec["means"]) - c_codec["means"])
            / c_codec["stds"],
            -10.0,
            10.0,
        ).astype(np.float32)
        self.c_codec_ = c_codec
        self.c_edges_ = _fit_ple_bins(c_valid_s, n_bins=self.n_bins)
        self.d_child_ = int(c_codec["n_cols"])

        # Fit summary standardization stats strictly on training rows
        c_raw_3d = np.zeros((N, L, Dc), dtype=np.float32)
        c_raw_3d[batch.child_mask] = c_valid_raw
        S_tr = compute_compact_summaries(c_raw_3d, batch.child_mask, batch.child_weights, self.ordered)
        self.s_mean_ = S_tr.mean(axis=0).astype(np.float32)
        s_sd = S_tr.std(axis=0).astype(np.float32)
        self.s_std_ = np.where(s_sd < 1e-6, 1.0, s_sd).astype(np.float32)
        self.d_summary_ = int(S_tr.shape[1])

        if y is not None:
            self.fit_target(y)
        return self

    def fit_target(self, y: np.ndarray) -> None:
        y_arr = np.asarray(y)
        if self.task == "classification":
            self.classes_ = np.unique(y_arr)
            self.n_classes_ = int(len(self.classes_))
        else:
            yf = y_arr.astype(np.float64)
            self.y_mean_ = float(np.mean(yf))
            sd = float(np.std(yf))
            self.y_std_ = sd if sd > 1e-6 else 1.0
            self.classes_ = None
            self.n_classes_ = 1

    def transform_target(self, y: np.ndarray) -> np.ndarray:
        y_arr = np.asarray(y)
        if self.task == "classification":
            assert self.classes_ is not None
            return np.searchsorted(self.classes_, y_arr).astype(np.int64)
        return ((y_arr.astype(np.float32) - self.y_mean_) / self.y_std_).astype(np.float32)

    def inverse_transform_target(self, y_pred: np.ndarray) -> np.ndarray:
        if self.task == "classification":
            assert self.classes_ is not None
            return self.classes_[np.asarray(y_pred, dtype=np.int64)]
        return (np.asarray(y_pred, dtype=np.float32) * self.y_std_ + self.y_mean_).astype(np.float32)

    def transform(self, batch: SetBatchArrays) -> dict[str, np.ndarray]:
        N, L, Dc = batch.X_child.shape
        g_raw, g_miss = _apply_table_numeric_codec(batch.X_global, self.g_codec_)
        g_fill = np.where(g_miss, self.g_codec_["means"], g_raw)
        Xg_s = np.clip((g_fill - self.g_codec_["means"]) / self.g_codec_["stds"], -10.0, 10.0).astype(
            np.float32
        )
        Xg_s = np.where(g_miss, 0.0, Xg_s)

        c_raw_3d = np.zeros((N, L, Dc), dtype=np.float32)
        c_miss_3d = np.zeros((N, L, Dc), dtype=bool)
        if batch.child_mask.any():
            valid_raw, valid_miss = _apply_table_numeric_codec(
                batch.X_child[batch.child_mask], self.c_codec_
            )
            c_raw_3d[batch.child_mask] = valid_raw
            c_miss_3d[batch.child_mask] = valid_miss

        c_fill = np.where(c_miss_3d, self.c_codec_["means"][None, None, :], c_raw_3d)
        Xc_s = np.clip(
            (c_fill - self.c_codec_["means"][None, None, :]) / self.c_codec_["stds"][None, None, :],
            -10.0,
            10.0,
        ).astype(np.float32)
        Xc_s = np.where(c_miss_3d | (~batch.child_mask[:, :, None]), 0.0, Xc_s)

        w_for_sum = batch.child_weights if self.has_weights_ else None
        if self.has_weights_ and w_for_sum is None:
            lengths = np.maximum(batch.child_mask.sum(axis=1, keepdims=True), 1).astype(np.float32)
            w_for_sum = batch.child_mask.astype(np.float32) / lengths

        S_raw = compute_compact_summaries(c_raw_3d, batch.child_mask, w_for_sum, self.ordered)
        S_s = np.clip((S_raw - self.s_mean_) / self.s_std_, -10.0, 10.0).astype(np.float32)

        w = w_for_sum
        if w is None:
            lengths = np.maximum(batch.child_mask.sum(axis=1, keepdims=True), 1).astype(np.float32)
            w = batch.child_mask.astype(np.float32) / lengths

        return {
            "X_global": Xg_s,
            "g_missing": g_miss.astype(bool),
            "X_child": Xc_s,
            "X_child_raw": c_raw_3d,
            "c_missing": c_miss_3d.astype(bool),
            "child_mask": batch.child_mask.astype(bool),
            "child_pos": batch.child_pos.astype(np.float32),
            "child_weights": w.astype(np.float32),
            "X_summary": S_s,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "ordered": self.ordered,
            "n_bins": self.n_bins,
            "task": self.task,
            "g_codec": self.g_codec_,
            "c_codec": self.c_codec_,
            "g_edges": self.g_edges_,
            "c_edges": self.c_edges_,
            "s_mean": self.s_mean_,
            "s_std": self.s_std_,
            "d_global": self.d_global_,
            "d_child": self.d_child_,
            "d_summary": self.d_summary_,
            "has_weights": self.has_weights_,
            "y_mean": self.y_mean_,
            "y_std": self.y_std_,
            "classes": self.classes_,
            "n_classes": self.n_classes_,
        }

    @classmethod
    def from_state_dict(cls, sd: dict[str, Any]) -> "SetTabularPreprocessor":
        obj = cls(ordered=bool(sd["ordered"]), n_bins=int(sd["n_bins"]), task=str(sd["task"]))
        obj.g_codec_ = sd["g_codec"]
        obj.c_codec_ = sd["c_codec"]
        obj.g_edges_ = np.asarray(sd["g_edges"], dtype=np.float32)
        obj.c_edges_ = np.asarray(sd["c_edges"], dtype=np.float32)
        obj.s_mean_ = np.asarray(sd["s_mean"], dtype=np.float32)
        obj.s_std_ = np.asarray(sd["s_std"], dtype=np.float32)
        obj.d_global_ = int(sd["d_global"])
        obj.d_child_ = int(sd["d_child"])
        obj.d_summary_ = int(sd["d_summary"])
        obj.has_weights_ = bool(sd["has_weights"])
        obj.y_mean_ = float(sd["y_mean"])
        obj.y_std_ = float(sd["y_std"])
        obj.classes_ = sd["classes"]
        obj.n_classes_ = int(sd["n_classes"])
        return obj


# ---------------------------------------------------------------------------
# Neural Building Blocks
# ---------------------------------------------------------------------------

class SetTabMHead(nn.Module):
    """Rank-1 BatchEnsemble MLP head (`TabM`, Gorishniy et al. ICLR 2025) supporting reg & cls."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 1,
        hidden_dim: int = 224,
        k: int = 16,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.k = k
        self.out_dim = out_dim
        self.norm_in = nn.LayerNorm(in_dim)

        self.r1 = nn.Parameter(torch.empty(k, in_dim))
        self.s1 = nn.Parameter(torch.empty(k, hidden_dim))
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.b1 = nn.Parameter(torch.zeros(k, hidden_dim))
        self.drop = nn.Dropout(dropout)

        self.r2 = nn.Parameter(torch.empty(k, hidden_dim))
        self.s2 = nn.Parameter(torch.empty(k, hidden_dim))
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.b2 = nn.Parameter(torch.zeros(k, hidden_dim))

        self.head_w = nn.Parameter(torch.empty(k, hidden_dim, out_dim))
        self.head_b = nn.Parameter(torch.zeros(k, out_dim))

        nn.init.normal_(self.r1, mean=1.0, std=0.15)
        nn.init.normal_(self.s1, mean=1.0, std=0.15)
        nn.init.normal_(self.r2, mean=1.0, std=0.15)
        nn.init.normal_(self.s2, mean=1.0, std=0.15)
        nn.init.normal_(self.head_w, mean=0.0, std=1.0 / math.sqrt(hidden_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, in_dim) -> (B, K, out_dim)
        x = self.norm_in(x)
        h = x.unsqueeze(1) * self.r1.unsqueeze(0)
        h = F.linear(h, self.fc1.weight) * self.s1.unsqueeze(0) + self.b1.unsqueeze(0)
        h = self.drop(F.silu(h))
        h2 = h * self.r2.unsqueeze(0)
        h2 = F.linear(h2, self.fc2.weight) * self.s2.unsqueeze(0) + self.b2.unsqueeze(0)
        h = h + self.drop(F.silu(h2))
        return torch.einsum("bkh,kho->bko", h, self.head_w) + self.head_b.unsqueeze(0)


class ContinuousOrderEncoder(nn.Module):
    """Length-extrapolating continuous Fourier positional/recency encoding for ordered sequences."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.register_buffer(
            "freqs", torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0, 32.0], dtype=torch.float32)
        )
        in_dim = 3 + 3 * 2 * 6
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, child_mask: torch.Tensor, child_pos: torch.Tensor) -> torch.Tensor:
        B, L = child_mask.shape
        idx = torch.arange(L, device=child_pos.device, dtype=torch.float32).unsqueeze(0).expand(B, L)
        lengths = child_mask.sum(dim=1, keepdim=True).float().clamp_min(1.0)
        rev_dist = ((lengths - 1.0 - idx).clamp_min(0.0)) / 10.0
        fwd_dist = idx / 10.0
        coords = torch.stack([child_pos, rev_dist, fwd_dist], dim=-1)
        angles = coords.unsqueeze(-1) * self.freqs.view(1, 1, 1, -1) * math.pi
        feats = torch.cat(
            [coords, torch.sin(angles).reshape(B, L, -1), torch.cos(angles).reshape(B, L, -1)],
            dim=-1,
        )
        return self.mlp(feats) * child_mask.unsqueeze(-1).float()


class WeightedLayerScaleBlock(nn.Module):
    """Pre-LN Transformer block with LayerScale gates & per-head log-weight attention bias."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        ff_mult: int = 2,
        dropout: float = 0.10,
        init_scale: float = 0.05,
        use_weight_bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        if use_weight_bias:
            self.weight_beta = nn.Parameter(torch.linspace(-0.3, 0.8, n_heads))
        else:
            self.weight_beta = None

        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )

        self.gamma_1 = nn.Parameter(torch.full((d_model,), init_scale))
        self.gamma_2 = nn.Parameter(torch.full((d_model,), init_scale))

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        key_log_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, S, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.weight_beta is not None and key_log_weights is not None:
            bias = self.weight_beta.view(1, self.n_heads, 1, 1) * key_log_weights.view(B, 1, 1, S)
            scores = scores + bias
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.view(B, 1, 1, S), -1e9)

        attn = self.attn_drop(F.softmax(scores, dim=-1))
        out = self.resid_drop(self.proj(torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D)))
        x = x + self.gamma_1 * out
        x = x + self.gamma_2 * self.ff(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Set/Sequence JEPA Encoder, Predictor, and Complete Network
# ---------------------------------------------------------------------------

class SetJEPAEncoder(nn.Module):
    """Joint Parent-Child 3D Encoder with exact permutation invariance (`ordered=False`)
    or causal recurrence + continuous positional encoding (`ordered=True`).
    """

    def __init__(
        self,
        d_global: int,
        d_child: int,
        d_summary: int,
        g_edges: np.ndarray,
        c_edges: np.ndarray,
        *,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        n_fusion: int = 4,
        dropout: float = 0.10,
        ordered: bool = False,
        has_weights: bool = False,
        use_summary_skip: bool = False,
    ) -> None:
        super().__init__()
        self.d_global = d_global
        self.d_child = d_child
        self.d_summary = d_summary
        self.d_model = d_model
        self.n_fusion = n_fusion
        self.ordered = ordered
        self.has_weights = has_weights
        self.use_summary_skip = use_summary_skip
        n_bins = g_edges.shape[1] - 1

        self.register_buffer("g_edges", torch.tensor(g_edges, dtype=torch.float32))
        self.register_buffer("c_edges", torch.tensor(c_edges, dtype=torch.float32))

        self.g_proj = nn.Linear(1 + n_bins + 1, d_model)
        self.g_feat_id = nn.Parameter(torch.randn(1, d_global, d_model) * 0.02)
        self.g_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        if use_summary_skip:
            self.summary_enc: nn.Module | None = nn.Sequential(
                nn.Linear(d_summary, d_model * 2),
                nn.LayerNorm(d_model * 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
            )
        else:
            self.summary_enc = None

        c_in = d_child * (1 + n_bins + 1)
        self.lot_tokenizer = nn.Sequential(
            nn.Linear(c_in, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.c_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        if ordered:
            self.pos_enc: nn.Module | None = ContinuousOrderEncoder(d_model)
            self.seq_gru: nn.GRU | None = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
            self.seq_gru_norm: nn.LayerNorm | None = nn.LayerNorm(d_model)
            self.gru_gate: nn.Parameter | None = nn.Parameter(torch.full((d_model,), 1.0))
        else:
            self.pos_enc = None
            self.seq_gru = None
            self.seq_gru_norm = None
            self.gru_gate = None

        self.fusion_tokens = nn.Parameter(torch.randn(1, n_fusion, d_model) * 0.02)
        self.len_proj = nn.Linear(1, d_model)

        blk_init = 0.50 if ordered else 0.05
        self.blocks = nn.ModuleList(
            [
                WeightedLayerScaleBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    ff_mult=2,
                    dropout=dropout,
                    init_scale=blk_init,
                    use_weight_bias=has_weights,
                )
                for _ in range(n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)

    def _apply_causal_gru(self, c_tok: torch.Tensor, vis_mask: torch.Tensor) -> torch.Tensor:
        """Unidirectional causal GRU cleanly handling variable lengths without pack_padded_sequence."""
        assert self.seq_gru is not None and self.seq_gru_norm is not None and self.gru_gate is not None
        B, L, D = c_tok.shape
        lengths = vis_mask.sum(dim=1).clamp_min(1)
        idx = torch.arange(L, device=c_tok.device).unsqueeze(0)
        is_prefix = ((idx < lengths.unsqueeze(1)) == vis_mask).all()
        if is_prefix:
            gru_out, _ = self.seq_gru(c_tok)
            return self.seq_gru_norm(c_tok + self.gru_gate * gru_out) * vis_mask.unsqueeze(-1).float()
        order = (~vis_mask).long().argsort(dim=1, stable=True)
        c_compact = torch.gather(c_tok, 1, order.unsqueeze(-1).expand(-1, -1, D))
        gru_out, _ = self.seq_gru(c_compact)
        res_compact = self.seq_gru_norm(c_compact + self.gru_gate * gru_out)
        out = torch.zeros_like(c_tok)
        out.scatter_(1, order.unsqueeze(-1).expand(-1, -1, D), res_compact)
        return out * vis_mask.unsqueeze(-1).float()

    def forward(
        self,
        X_global: torch.Tensor,
        X_child: torch.Tensor,
        child_mask: torch.Tensor,
        child_pos: torch.Tensor,
        child_weights: torch.Tensor,
        X_summary: torch.Tensor | None = None,
        g_feat_mask: torch.Tensor | None = None,
        c_feat_mask: torch.Tensor | None = None,
        active_child_mask: torch.Tensor | None = None,
        hide_summary: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        B, L, _ = X_child.shape
        device = X_child.device
        vis_child_mask = child_mask if active_child_mask is None else (child_mask & active_child_mask)

        # 1. Global tokens
        if g_feat_mask is None:
            g_m = torch.zeros_like(X_global)
            Xg_eff = X_global
        else:
            g_m = g_feat_mask.float()
            Xg_eff = X_global * (1.0 - g_m)
        g_ple = _apply_ple_torch(Xg_eff, self.g_edges) * (1.0 - g_m.unsqueeze(-1))
        g_cat = torch.cat([Xg_eff.unsqueeze(-1), g_ple, g_m.unsqueeze(-1)], dim=-1)
        g_tok = self.g_proj(g_cat) + self.g_feat_id + self.g_type_emb

        # 2. Child (lot) tokens
        if c_feat_mask is None:
            c_m = torch.zeros_like(X_child)
            Xc_eff = X_child
        else:
            c_m = c_feat_mask.float()
            Xc_eff = X_child * (1.0 - c_m)
        c_ple = _apply_ple_torch(Xc_eff, self.c_edges) * (1.0 - c_m.unsqueeze(-1))
        c_cat = torch.cat([Xc_eff.unsqueeze(-1), c_ple, c_m.unsqueeze(-1)], dim=-1).reshape(B, L, -1)
        c_tok = self.lot_tokenizer(c_cat) + self.c_type_emb
        if self.pos_enc is not None:
            c_tok = c_tok + self.pos_enc(child_mask, child_pos)
        c_tok = c_tok * vis_child_mask.unsqueeze(-1).float()
        if self.seq_gru is not None:
            c_tok = self._apply_causal_gru(c_tok, vis_child_mask)

        # 3. Fusion & optional Summary Context tokens
        lengths = vis_child_mask.sum(dim=1, keepdim=True).float().clamp_min(1.0)
        f_tok = self.fusion_tokens.expand(B, -1, -1) + self.len_proj(torch.log1p(lengths)).unsqueeze(1)

        s_tok_out: torch.Tensor | None = None
        if self.summary_enc is not None:
            if X_summary is not None and not hide_summary:
                s_tok_out = self.summary_enc(X_summary)
            else:
                s_tok_out = torch.zeros((B, self.d_model), device=device, dtype=X_child.dtype)
            prefix = torch.cat([f_tok, s_tok_out.unsqueeze(1), g_tok], dim=1)
            n_prefix = self.n_fusion + 1 + self.d_global
        else:
            prefix = torch.cat([f_tok, g_tok], dim=1)
            n_prefix = self.n_fusion + self.d_global

        seq = torch.cat([prefix, c_tok], dim=1)
        prefix_pad = torch.zeros((B, n_prefix), dtype=torch.bool, device=device)
        if self.summary_enc is not None and hide_summary:
            prefix_pad[:, self.n_fusion] = True
        kpm = torch.cat([prefix_pad, ~vis_child_mask], dim=1)

        key_log_w: torch.Tensor | None = None
        if self.has_weights:
            w_eff = (child_weights * vis_child_mask.float()).clamp_min(1e-4)
            w_norm = w_eff / w_eff.sum(dim=1, keepdim=True).clamp_min(1e-6)
            rel_log_w = torch.log((w_norm * lengths).clamp(0.05, 10.0)) * vis_child_mask.float()
            key_log_w = torch.cat([torch.zeros((B, n_prefix), device=device), rel_log_w], dim=1)

        for blk in self.blocks:
            seq = blk(seq, key_padding_mask=kpm, key_log_weights=key_log_w)

        # Preserve physical token magnitudes on `h_c` before weighted/PNA readout!
        h_f = self.out_norm(seq[:, : self.n_fusion])
        h_g = self.out_norm(seq[:, n_prefix - self.d_global : n_prefix])
        h_c = seq[:, n_prefix:] * vis_child_mask.unsqueeze(-1).float()
        return h_f, h_g, h_c, s_tok_out


class SetJEPAPredictor(nn.Module):
    """Latent token predictor, Delta-Latent future/subset predictor, and Masked-Cell auxiliary head."""

    def __init__(self, d_model: int, d_child: int, n_heads: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.feat_pred_block = WeightedLayerScaleBlock(
            d_model, n_heads=n_heads, ff_mult=2, dropout=dropout, init_scale=0.5, use_weight_bias=False
        )
        self.feat_pred_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.subset_pred = nn.Sequential(
            nn.LayerNorm(d_model + 3),
            nn.Linear(d_model + 3, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.delta_pred = nn.Sequential(
            nn.LayerNorm(d_model + 3),
            nn.Linear(d_model + 3, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.cell_aux_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_child),
        )

    def predict_tokens(
        self,
        h_f: torch.Tensor,
        h_g: torch.Tensor,
        h_c: torch.Tensor,
        child_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, n_f, _ = h_f.shape
        d_g = h_g.shape[1]
        seq = torch.cat([h_f, h_g, h_c], dim=1)
        prefix_pad = torch.zeros((B, n_f + d_g), dtype=torch.bool, device=h_f.device)
        kpm = torch.cat([prefix_pad, ~child_mask], dim=1)
        tr = self.feat_pred_block(seq, key_padding_mask=kpm)
        out = self.feat_pred_head(tr)
        pred_g = out[:, n_f : n_f + d_g]
        pred_c = out[:, n_f + d_g :] * child_mask.unsqueeze(-1).float()
        pred_cells = self.cell_aux_head(tr[:, n_f + d_g :])
        return pred_g, pred_c, pred_cells

    def predict_heldout(
        self,
        h_f_ctx: torch.Tensor,
        ho_frac: torch.Tensor,
        ho_pos_mean: torch.Tensor,
        ho_weight_sum: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = h_f_ctx.mean(dim=1)
        cond = torch.stack([ho_frac, ho_pos_mean, ho_weight_sum], dim=-1)
        inp = torch.cat([ctx, cond], dim=-1)
        return self.subset_pred(inp), self.delta_pred(inp)


class SetTabJEPANet(nn.Module):
    """Unified 3D Set & Sequence TabJEPA network (Regression & Classification)."""

    def __init__(
        self,
        d_global: int,
        d_child: int,
        d_summary: int,
        g_edges: np.ndarray,
        c_edges: np.ndarray,
        *,
        out_dim: int = 1,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        n_fusion: int = 4,
        tabm_k: int = 16,
        hidden_dim: int = 224,
        dropout: float = 0.10,
        ordered: bool = False,
        has_weights: bool = False,
        use_summary_skip: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_child = d_child
        self.out_dim = out_dim
        self.ordered = ordered
        self.has_weights = has_weights
        self.use_summary_skip = use_summary_skip

        self.encoder = SetJEPAEncoder(
            d_global=d_global,
            d_child=d_child,
            d_summary=d_summary,
            g_edges=g_edges,
            c_edges=c_edges,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            n_fusion=n_fusion,
            dropout=dropout,
            ordered=ordered,
            has_weights=has_weights,
            use_summary_skip=use_summary_skip,
        )
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.target_encoder.eval()

        self.predictor = SetJEPAPredictor(d_model=d_model, d_child=d_child, n_heads=n_heads, dropout=0.05)
        self.sigreg = SIGRegRegularizer(num_proj=32, n_knots=11, t_max=2.8, weight=1.0)

        # Clean length-extrapolation-safe PNA pools (no unconstrained log_L multiplier):
        # Fusion_mean + Global_mean + [mean, std, max, min, (wmean), (last)] + optional gated summary
        n_pna = 4 + (1 if has_weights else 0) + (1 if ordered else 0)
        n_pools = 2 + n_pna + (1 if use_summary_skip else 0)
        self.summary_gate: nn.Parameter | None = (
            nn.Parameter(torch.full((d_model,), 0.10)) if use_summary_skip else None
        )
        self.head = SetTabMHead(
            n_pools * d_model, out_dim=out_dim, hidden_dim=hidden_dim, k=tabm_k, dropout=dropout
        )

    @torch.no_grad()
    def update_ema(self, momentum: float) -> None:
        for p_on, p_tg in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_tg.data.mul_(momentum).add_(p_on.data, alpha=1.0 - momentum)

    def _pool_pna(
        self,
        h_f: torch.Tensor,
        h_g: torch.Tensor,
        h_c: torch.Tensor,
        s_tok: torch.Tensor | None,
        child_mask: torch.Tensor,
        child_weights: torch.Tensor,
    ) -> torch.Tensor:
        B = h_c.shape[0]
        m_f = child_mask.unsqueeze(-1).float()
        lengths = child_mask.sum(dim=1, keepdim=True).float().clamp_min(1.0)

        f_mean = h_f.mean(dim=1)
        g_mean = h_g.mean(dim=1)
        c_mean = h_c.sum(dim=1) / lengths
        c_var = (((h_c - c_mean.unsqueeze(1)) ** 2) * m_f).sum(dim=1) / lengths
        c_std = torch.sqrt(c_var.clamp_min(1e-5))
        c_max = h_c.masked_fill(~child_mask.unsqueeze(-1), -1e4).max(dim=1).values
        c_min = h_c.masked_fill(~child_mask.unsqueeze(-1), 1e4).min(dim=1).values

        pools = [f_mean, g_mean, c_mean, c_std, c_max, c_min]
        if self.has_weights:
            w = (child_weights * child_mask.float()).unsqueeze(-1)
            w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
            pools.append((h_c * w).sum(dim=1))
        if self.ordered:
            last_idx = (child_mask.sum(dim=1).clamp_min(1) - 1).long()
            pools.append(h_c[torch.arange(B, device=h_c.device), last_idx])
        if self.use_summary_skip and s_tok is not None and self.summary_gate is not None:
            pools.append(self.summary_gate * s_tok)
        return torch.cat(pools, dim=-1)

    def encode_batch(
        self,
        X_global: torch.Tensor,
        X_child: torch.Tensor,
        child_mask: torch.Tensor,
        child_pos: torch.Tensor,
        child_weights: torch.Tensor,
        X_summary: torch.Tensor | None = None,
        g_missing: torch.Tensor | None = None,
        c_missing: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_f, h_g, h_c, s_tok = self.encoder(
            X_global, X_child, child_mask, child_pos, child_weights,
            X_summary=X_summary, g_feat_mask=g_missing, c_feat_mask=c_missing,
        )
        return self._pool_pna(h_f, h_g, h_c, s_tok, child_mask, child_weights)

    def forward(
        self,
        X_global: torch.Tensor,
        X_child: torch.Tensor,
        child_mask: torch.Tensor,
        child_pos: torch.Tensor,
        child_weights: torch.Tensor,
        X_summary: torch.Tensor | None = None,
        g_missing: torch.Tensor | None = None,
        c_missing: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feat = self.encode_batch(
            X_global, X_child, child_mask, child_pos, child_weights,
            X_summary=X_summary, g_missing=g_missing, c_missing=c_missing,
        )
        return self.head(feat)  # (B, K, out_dim)

    def compute_ssl_loss(
        self,
        X_global: torch.Tensor,
        X_child: torch.Tensor,
        child_mask: torch.Tensor,
        child_pos: torch.Tensor,
        child_weights: torch.Tensor,
        *,
        g_missing: torch.Tensor | None = None,
        c_missing: torch.Tensor | None = None,
        sigreg_weight: float = 0.08,
        aux_recon_weight: float = 0.50,
    ) -> torch.Tensor:
        """Unrecoverable Block-Masked + Delta-Latent 3D JEPA + SIGReg (no_dropout) + Masked-Cell Aux."""
        B, L, Dc = X_child.shape
        Dg = X_global.shape[1]
        device = X_child.device

        with torch.no_grad():
            self.target_encoder.eval()
            _, tg_g, tg_c, _ = self.target_encoder(
                X_global, X_child, child_mask, child_pos, child_weights,
                X_summary=None, g_feat_mask=g_missing, c_feat_mask=c_missing, hide_summary=True,
            )
            tg_g = F.layer_norm(tg_g, (self.d_model,))
            tg_c = F.layer_norm(tg_c, (self.d_model,))

        # 1. Unrecoverable 65% contiguous block-feature masking on selected target lots
        lot_is_target = (torch.rand(B, L, device=device) < 0.45) & child_mask
        none_tgt = ~lot_is_target.any(dim=1)
        if none_tgt.any():
            r_scores = torch.rand(B, L, device=device).masked_fill(~child_mask, -1.0)
            pick = r_scores.argmax(dim=1)
            lot_is_target[none_tgt, pick[none_tgt]] = True

        block_len = max(1, int(round(0.65 * Dc)))
        start_col = torch.randint(0, Dc, (B, L), device=device)
        col_idx = torch.arange(Dc, device=device).view(1, 1, Dc)
        rel_col = (col_idx - start_col.unsqueeze(-1)) % Dc
        c_block_mask = (rel_col < block_len) & lot_is_target.unsqueeze(-1)
        eff_c_mask = c_block_mask if c_missing is None else (c_block_mask | c_missing)
        if Dc > 1:
            all_m = eff_c_mask.all(dim=-1) & child_mask
            if all_m.any():
                anchor_col = (start_col + block_len) % Dc
                eff_c_mask.scatter_(2, anchor_col.unsqueeze(-1), False)

        g_block_mask = torch.rand(B, Dg, device=device) < 0.35
        if Dg > 1:
            g_all = g_block_mask.all(dim=-1)
            if g_all.any():
                g_block_mask[g_all, torch.randint(0, Dg, (int(g_all.sum()),), device=device)] = False
        else:
            g_block_mask.zero_()
        eff_g_mask = g_block_mask if g_missing is None else (g_block_mask | g_missing)

        h_f_m, h_g_m, h_c_m, _ = self.encoder(
            X_global, X_child, child_mask, child_pos, child_weights,
            X_summary=None, g_feat_mask=eff_g_mask, c_feat_mask=eff_c_mask, hide_summary=True,
        )
        pred_g, pred_c, pred_cells = self.predictor.predict_tokens(h_f_m, h_g_m, h_c_m, child_mask)
        pred_g = F.layer_norm(pred_g, (self.d_model,))
        pred_c = F.layer_norm(pred_c, (self.d_model,))

        c_err = F.smooth_l1_loss(pred_c, tg_c, reduction="none").mean(dim=-1)
        loss_c = (c_err * lot_is_target.float()).sum() / lot_is_target.float().sum().clamp_min(1.0)
        g_err = F.smooth_l1_loss(pred_g, tg_g, reduction="none").mean(dim=-1)
        g_mask_f = g_block_mask.float()
        loss_g = (g_err * g_mask_f).sum() / g_mask_f.sum().clamp_min(1.0)
        loss_feat = loss_c + 0.30 * loss_g

        if aux_recon_weight > 0.0:
            recon_mask = c_block_mask if c_missing is None else (c_block_mask & (~c_missing))
            cell_err = F.smooth_l1_loss(pred_cells, X_child, reduction="none")
            loss_aux = (cell_err * recon_mask.float()).sum() / recon_mask.float().sum().clamp_min(1.0)
        else:
            loss_aux = loss_feat.new_tensor(0.0)

        # 2. Contiguous Prefix->Future + Delta-Latent (ordered) OR Subset JEPA (unordered)
        lengths = child_mask.sum(dim=1)
        multi_idx = lengths >= 2
        if multi_idx.any():
            n_ctx = (lengths.float() * 0.65).floor().long().clamp_min(1)
            n_ctx = torch.minimum(n_ctx, (lengths - 1).clamp_min(1))
            if self.ordered:
                idx = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
                ctx_mask = (idx < n_ctx.unsqueeze(1)) & child_mask
                ho_mask = (idx >= n_ctx.unsqueeze(1)) & child_mask
            else:
                rand_scores = torch.rand(B, L, device=device).masked_fill(~child_mask, 2.0)
                ranks = rand_scores.argsort(dim=1).argsort(dim=1)
                ctx_mask = (ranks < n_ctx.unsqueeze(1)) & child_mask
                ho_mask = (~ctx_mask) & child_mask

            h_f_ctx, _, _, _ = self.encoder(
                X_global, X_child, child_mask, child_pos, child_weights,
                X_summary=None, g_feat_mask=g_missing, c_feat_mask=c_missing,
                active_child_mask=ctx_mask, hide_summary=True,
            )
            ho_cnt = ho_mask.sum(dim=1).float().clamp_min(1.0)
            ctx_cnt = ctx_mask.sum(dim=1).float().clamp_min(1.0)
            ho_frac = ho_cnt / lengths.float().clamp_min(1.0)
            ho_pos_mean = (
                (child_pos * ho_mask.float()).sum(dim=1) / ho_cnt
                if self.ordered
                else torch.zeros(B, device=device)
            )
            ho_w_sum = (child_weights * ho_mask.float()).sum(dim=1)

            pred_ho, pred_delta = self.predictor.predict_heldout(h_f_ctx, ho_frac, ho_pos_mean, ho_w_sum)
            pred_ho = F.layer_norm(pred_ho, (self.d_model,))

            tg_ho = (tg_c * ho_mask.unsqueeze(-1).float()).sum(dim=1) / ho_cnt.unsqueeze(-1)
            tg_ctx = (tg_c * ctx_mask.unsqueeze(-1).float()).sum(dim=1) / ctx_cnt.unsqueeze(-1)
            tg_ho_n = F.layer_norm(tg_ho, (self.d_model,))
            tg_delta = tg_ho - tg_ctx

            ho_err = F.smooth_l1_loss(pred_ho, tg_ho_n, reduction="none").mean(dim=-1)
            delta_err = F.smooth_l1_loss(pred_delta, tg_delta, reduction="none").mean(dim=-1)
            m_f = multi_idx.float()
            loss_subset = ((ho_err + 0.5 * delta_err) * m_f).sum() / m_f.sum().clamp_min(1.0)
        else:
            loss_subset = loss_feat.new_tensor(0.0)

        # 3. SIGReg inside no_dropout on clean Fusion & valid Child tokens
        with no_dropout(self.encoder):
            h_f_clean, _, h_c_clean, _ = self.encoder(
                X_global, X_child, child_mask, child_pos, child_weights,
                X_summary=None, g_feat_mask=g_missing, c_feat_mask=c_missing, hide_summary=True,
            )
            valid_c = h_c_clean[child_mask]
            if valid_c.shape[0] > 512:
                perm = torch.randperm(valid_c.shape[0], device=device)[:512]
                valid_c = valid_c[perm]
            f_flat = h_f_clean.reshape(-1, self.d_model)
            loss_sig_f = self.sigreg(f_flat) if f_flat.shape[0] >= 8 else loss_feat.new_tensor(0.0)
            loss_sig_c = self.sigreg(valid_c) if valid_c.shape[0] >= 8 else loss_feat.new_tensor(0.0)
            loss_sig = 0.5 * loss_sig_f + 0.5 * loss_sig_c

        return loss_feat + 0.5 * loss_subset + sigreg_weight * loss_sig + aux_recon_weight * loss_aux

    # -----------------------------------------------------------------------
    # Universal Hybrid Zero-Label OOD (Batch-Level & Per-Lot Fault Localization)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def _raw_ood_components(
        self,
        X_global: torch.Tensor,
        X_child: torch.Tensor,
        child_mask: torch.Tensor,
        child_pos: torch.Tensor,
        child_weights: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.eval()
        self.target_encoder.eval()
        B, L, Dc = X_child.shape
        device = X_child.device

        _, _, tg_c, _ = self.target_encoder(
            X_global, X_child, child_mask, child_pos, child_weights,
            X_summary=None, hide_summary=True,
        )
        tg_c_n = F.layer_norm(tg_c, (self.d_model,))

        # 1. Deterministic block-masked intra-lot surprise
        ctx_acc = torch.zeros((B, L), device=device)
        n_sweeps = min(Dc, 7)
        block_len = max(1, int(round(0.55 * Dc)))
        col_idx = torch.arange(Dc, device=device).view(1, 1, Dc)
        for sw in range(n_sweeps):
            st = (sw * Dc) // n_sweeps
            rel = (col_idx - st) % Dc
            c_m = (rel < block_len) & child_mask.unsqueeze(-1)
            h_f, h_g, h_c, _ = self.encoder(
                X_global, X_child, child_mask, child_pos, child_weights,
                X_summary=None, c_feat_mask=c_m, hide_summary=True,
            )
            _, pred_c, _ = self.predictor.predict_tokens(h_f, h_g, h_c, child_mask)
            pred_c = F.layer_norm(pred_c, (self.d_model,))
            ctx_acc += ((pred_c - tg_c_n) ** 2).mean(dim=-1) * child_mask.float()
        ctx_lot_err = (ctx_acc / float(n_sweeps)).cpu().numpy()

        # 2. Leave-one-lot-out cross-lot coherence surprise (capped at 32 lots for efficiency)
        lolo_err = torch.zeros((B, L), device=device)
        lengths = child_mask.sum(dim=1).float().clamp_min(1.0)
        n_lolo = min(L, 32)
        for l_idx in range(n_lolo):
            has_l = child_mask[:, l_idx] & (lengths >= 2)
            if not has_l.any():
                continue
            active = child_mask.clone()
            active[:, l_idx] = False
            h_f_ctx, _, _, _ = self.encoder(
                X_global, X_child, child_mask, child_pos, child_weights,
                X_summary=None, active_child_mask=active, hide_summary=True,
            )
            ho_frac = 1.0 / lengths
            ho_pos = child_pos[:, l_idx] if self.ordered else torch.zeros(B, device=device)
            ho_w = child_weights[:, l_idx]
            pred_ho, _ = self.predictor.predict_heldout(h_f_ctx, ho_frac, ho_pos, ho_w)
            pred_ho = F.layer_norm(pred_ho, (self.d_model,))
            err_l = ((pred_ho - tg_c_n[:, l_idx]) ** 2).mean(dim=-1)
            lolo_err[:, l_idx] = torch.where(has_l, err_l, torch.zeros_like(err_l))
        lolo_lot_err = lolo_err.cpu().numpy()

        # 3. Contiguous Prefix -> Future Forecasting surprise (ordered sequences)
        seq_err = torch.zeros((B,), device=device)
        if self.ordered:
            n_ctx = (lengths * 0.55).floor().long().clamp_min(1)
            n_ctx = torch.minimum(n_ctx, (lengths.long() - 1).clamp_min(1))
            idx = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
            ctx_mask = (idx < n_ctx.unsqueeze(1)) & child_mask
            ho_mask = (idx >= n_ctx.unsqueeze(1)) & child_mask
            ho_cnt = ho_mask.sum(dim=1).float().clamp_min(1.0)
            ctx_cnt = ctx_mask.sum(dim=1).float().clamp_min(1.0)
            h_f_ctx, _, _, _ = self.encoder(
                X_global, X_child, child_mask, child_pos, child_weights,
                X_summary=None, active_child_mask=ctx_mask, hide_summary=True,
            )
            ho_frac = ho_cnt / lengths
            ho_pos = (child_pos * ho_mask.float()).sum(dim=1) / ho_cnt
            ho_w = (child_weights * ho_mask.float()).sum(dim=1)
            pred_ho, pred_delta = self.predictor.predict_heldout(h_f_ctx, ho_frac, ho_pos, ho_w)
            pred_ho = F.layer_norm(pred_ho, (self.d_model,))
            tg_ho = (tg_c * ho_mask.unsqueeze(-1).float()).sum(dim=1) / ho_cnt.unsqueeze(-1)
            tg_ctx = (tg_c * ctx_mask.unsqueeze(-1).float()).sum(dim=1) / ctx_cnt.unsqueeze(-1)
            tg_ho_n = F.layer_norm(tg_ho, (self.d_model,))
            seq_err = ((pred_ho - tg_ho_n) ** 2).mean(dim=-1) + 0.5 * (
                (pred_delta - (tg_ho - tg_ctx)) ** 2
            ).mean(dim=-1)
        return ctx_lot_err, lolo_lot_err, seq_err.cpu().numpy()

    @torch.no_grad()
    def fit_latent_ood_stats(
        self,
        X_global: torch.Tensor,
        X_child: torch.Tensor,
        child_mask: torch.Tensor,
        child_pos: torch.Tensor,
        child_weights: torch.Tensor,
        batch_size: int = 256,
    ) -> dict[str, np.ndarray]:
        self.eval()
        self.target_encoder.eval()
        N = X_global.shape[0]
        all_lots, all_ctx, all_lolo, all_seq = [], [], [], []
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            _, _, tg_c, _ = self.target_encoder(
                X_global[s:e], X_child[s:e], child_mask[s:e], child_pos[s:e], child_weights[s:e],
                X_summary=None, hide_summary=True,
            )
            all_lots.append(tg_c[child_mask[s:e]].cpu().numpy())
            c_e, l_e, s_e = self._raw_ood_components(
                X_global[s:e], X_child[s:e], child_mask[s:e], child_pos[s:e], child_weights[s:e]
            )
            m_np = child_mask[s:e].cpu().numpy()
            all_ctx.append(c_e[m_np])
            all_lolo.append(l_e[m_np])
            all_seq.append(s_e)

        Z = np.concatenate(all_lots, axis=0).astype(np.float64)
        mu = Z.mean(axis=0)
        cov = np.cov(Z, rowvar=False) + np.eye(Z.shape[1]) * 1e-2
        inv_cov = np.linalg.inv(cov)

        diff = Z - mu
        maha_tr = np.sqrt(np.maximum(0.0, np.sum((diff @ inv_cov) * diff, axis=1)))
        ctx_tr = np.concatenate(all_ctx)
        lolo_tr = np.concatenate(all_lolo)
        seq_tr = np.concatenate(all_seq)

        def _iqr(a: np.ndarray) -> float:
            return float(max(np.percentile(a, 75) - np.percentile(a, 25), 1e-4))

        return {
            "mu": mu.astype(np.float32),
            "inv_cov": inv_cov.astype(np.float32),
            "maha_med": np.array(np.median(maha_tr), dtype=np.float32),
            "maha_iqr": np.array(_iqr(maha_tr), dtype=np.float32),
            "ctx_med": np.array(np.median(ctx_tr), dtype=np.float32),
            "ctx_iqr": np.array(_iqr(ctx_tr), dtype=np.float32),
            "lolo_med": np.array(np.median(lolo_tr), dtype=np.float32),
            "lolo_iqr": np.array(_iqr(lolo_tr), dtype=np.float32),
            "seq_med": np.array(np.median(seq_tr), dtype=np.float32),
            "seq_iqr": np.array(_iqr(seq_tr), dtype=np.float32),
        }

    @torch.no_grad()
    def score_hybrid_ood(
        self,
        X_global: torch.Tensor,
        X_child: torch.Tensor,
        child_mask: torch.Tensor,
        child_pos: torch.Tensor,
        child_weights: torch.Tensor,
        stats: dict[str, np.ndarray],
        *,
        mode: str = "hybrid",
        batch_size: int = 256,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute `(batch_ood_scores [N], lot_ood_scores [N, L])` with zero labels."""
        if mode not in ("hybrid", "contextual"):
            raise ValueError(f"OOD mode must be 'hybrid' or 'contextual', got {mode!r}.")
        self.eval()
        self.target_encoder.eval()
        N, L, _ = X_child.shape
        mask_np = child_mask.cpu().numpy()

        lot_ctx = np.zeros((N, L), dtype=np.float32)
        lot_lolo = np.zeros((N, L), dtype=np.float32)
        lot_maha = np.zeros((N, L), dtype=np.float32)
        batch_seq = np.zeros((N,), dtype=np.float32)

        mu = stats["mu"]
        inv_cov = stats["inv_cov"]
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            c_e, l_e, s_e = self._raw_ood_components(
                X_global[s:e], X_child[s:e], child_mask[s:e], child_pos[s:e], child_weights[s:e]
            )
            lot_ctx[s:e] = c_e
            lot_lolo[s:e] = l_e
            batch_seq[s:e] = s_e
            _, _, tg_c, _ = self.target_encoder(
                X_global[s:e], X_child[s:e], child_mask[s:e], child_pos[s:e], child_weights[s:e],
                X_summary=None, hide_summary=True,
            )
            diff = tg_c.cpu().numpy() - mu[None, None, :]
            m_sq = np.einsum("bli,ij,blj->bl", diff, inv_cov, diff)
            lot_maha[s:e] = np.sqrt(np.maximum(0.0, m_sq)) * mask_np[s:e]

        z_ctx = (lot_ctx - float(stats["ctx_med"])) / float(stats["ctx_iqr"])
        z_lolo = (lot_lolo - float(stats["lolo_med"])) / float(stats["lolo_iqr"])
        z_maha = (lot_maha - float(stats["maha_med"])) / float(stats["maha_iqr"])
        z_seq = (batch_seq - float(stats["seq_med"])) / float(stats["seq_iqr"])

        if mode == "contextual":
            lot_scores = (0.5 * z_ctx + 0.5 * z_lolo) * mask_np
        else:
            lot_scores = (0.35 * z_ctx + 0.35 * z_lolo + 0.30 * z_maha) * mask_np

        batch_scores = np.zeros(N, dtype=np.float32)
        for i in range(N):
            L_i = int(mask_np[i].sum())
            if L_i == 0:
                continue
            ls = lot_scores[i, :L_i]
            seq_bonus = 0.6 * float(z_seq[i]) if self.ordered else 0.0
            batch_scores[i] = float(np.max(ls) + 0.25 * np.mean(ls)) + seq_bonus
        return batch_scores, lot_scores

    @torch.no_grad()
    def representation_health(
        self,
        X_global: torch.Tensor,
        X_child: torch.Tensor,
        child_mask: torch.Tensor,
        child_pos: torch.Tensor,
        child_weights: torch.Tensor,
        X_summary: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Compute dead_dims_pct, mean_dim_std, RankMe, and amplitude-gated RankMe."""
        self.eval()
        h_f, _, _, _ = self.encoder(
            X_global, X_child, child_mask, child_pos, child_weights, X_summary=X_summary
        )
        z = h_f.mean(dim=1).cpu().numpy().astype(np.float64)
        stds = z.std(axis=0)
        dead_pct = float(100.0 * np.mean(stds < 1e-3))
        mean_std = float(np.mean(stds))
        z_c = z - z.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(z_c, compute_uv=False)
        p = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
        p = p[p > 1e-12]
        rankme = float(np.exp(-np.sum(p * np.log(p))))
        # Amplitude-gated RankMe (SADL#16 hygiene)
        gate = float(min(1.0, mean_std / 0.10))
        return {
            "dead_dims_pct": dead_pct,
            "mean_dim_std": mean_std,
            "rankme": rankme,
            "gated_rankme": rankme * gate,
        }


def pretrain_set_ood_backbone(
    d_global: int,
    d_child: int,
    d_summary: int,
    g_edges: np.ndarray,
    c_edges: np.ndarray,
    tr_tensors: dict[str, torch.Tensor],
    *,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 3,
    n_fusion: int = 4,
    ordered: bool = False,
    has_weights: bool = False,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    seed: int = 42,
    device: torch.device,
) -> tuple[SetTabJEPANet, dict[str, np.ndarray]]:
    """Train a dedicated untouched Pure-SSL 3D JEPA snapshot strictly for Zero-Label Hybrid OOD."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 101)
    N = int(tr_tensors["X_global"].shape[0])
    eff_bs = min(batch_size, max(16, N // 8))

    ood_net = SetTabJEPANet(
        d_global=d_global,
        d_child=d_child,
        d_summary=d_summary,
        g_edges=g_edges,
        c_edges=c_edges,
        out_dim=1,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        n_fusion=n_fusion,
        tabm_k=4,
        hidden_dim=64,
        dropout=0.05,
        ordered=ordered,
        has_weights=has_weights,
        use_summary_skip=False,
    ).to(device)

    params = list(ood_net.encoder.parameters()) + list(ood_net.predictor.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    total_steps = max(1, epochs * max(1, math.ceil(N / eff_bs)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
    ema_start = 0.96 if total_steps < 250 else 0.990
    step_i = 0

    for _ in range(epochs):
        ood_net.train()
        perm = rng.permutation(N)
        for s in range(0, N, eff_bs):
            b = perm[s : s + eff_bs]
            if len(b) < 4:
                continue
            b_t = torch.tensor(b, dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            loss = ood_net.compute_ssl_loss(
                tr_tensors["X_global"][b_t],
                tr_tensors["X_child"][b_t],
                tr_tensors["child_mask"][b_t],
                tr_tensors["child_pos"][b_t],
                tr_tensors["child_weights"][b_t],
                g_missing=tr_tensors["g_missing"][b_t],
                c_missing=tr_tensors["c_missing"][b_t],
                sigreg_weight=0.14,
                aux_recon_weight=0.35,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()
            step_i += 1
            prog = min(1.0, step_i / total_steps)
            ema_m = ema_start + (0.999 - ema_start) * 0.5 * (1.0 - math.cos(math.pi * prog))
            ood_net.update_ema(ema_m)

    ood_net.eval()
    stats = ood_net.fit_latent_ood_stats(
        tr_tensors["X_global"],
        tr_tensors["X_child"],
        tr_tensors["child_mask"],
        tr_tensors["child_pos"],
        tr_tensors["child_weights"],
    )
    return ood_net, stats
