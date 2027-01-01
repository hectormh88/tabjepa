"""Reproducible benchmark suite for `tabjepa` vs XGBoost & LightGBM.

Supports two suites:
  1. `--suite standard6 --data-dir <dir>`:
     Evaluates `tabjepa` (`preset="auto"`, `readout="auto"`) on fixed splits of the 6
     standard T-JEPA datasets (`california`, `adult`, `helena`, `higgs`, `jannis`, `aloi`).
  2. `--suite unseen`:
     Downloads 3 diverse real-world datasets from OpenML never seen during `tabjepa`
     rule design (`bank-marketing`, `credit-default`, `diamonds`) and benchmarks
     `tabjepa` blind against XGBoost and LightGBM on identical 70/15/15 splits.

On every dataset, also evaluates `tabjepa`'s native superpowers using the exact same
fitted model:
  - 40% MCAR test-time missing values (`TabJEPA` vs `XGBoost-NaN` vs `LightGBM-NaN`)
  - Zero-label OOD detection (`NoiseDrift` & `ColSwap`: `JEPA-Loc` vs `XGBoost` uncertainty)
  - `S²-JEPA` sparse retrieval compression (`sparsity %`)
  - `feature_importances_` & zero-label `column_diagnostics()`
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import fetch_openml
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    log_loss,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier, XGBRegressor

from tabjepa import TabJEPAClassifier, TabJEPARegressor
from tabjepa import __version__ as TABJEPA_VERSION
from tabjepa.preprocess import TabularPreprocessor
from tabjepa.superpowers import compute_ece

warnings.filterwarnings("ignore", category=UserWarning)

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"


def _atomic_save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _eval_metrics(
    task_type: str, y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray | None
) -> dict[str, float]:
    if task_type == "regression":
        return {
            "rmse": float(root_mean_squared_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
        }
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    if probs is not None:
        p = np.clip(probs, 1e-7, 1.0 - 1e-7)
        p = p / p.sum(axis=1, keepdims=True)
        out["logloss"] = float(log_loss(y_true, p, labels=list(range(p.shape[1]))))
        out["ece"] = float(compute_ece(p, y_true.astype(np.int64)))
        if task_type == "binary":
            out["roc_auc"] = float(roc_auc_score(y_true, p[:, 1]))
    return out


def _xgb_uncertainty(probs: np.ndarray) -> np.ndarray:
    """Standard supervised uncertainty baseline: 1 - max_class_prob."""
    return (1.0 - probs.max(axis=1)).astype(np.float64)


def _inject_mcar_nan_df_or_arr(X: Any, rate: float, seed: int) -> Any:
    rng = np.random.default_rng(seed)
    if isinstance(X, pd.DataFrame):
        out = X.copy()
        mask = rng.random(out.shape) < rate
        for c in range(out.shape[1]):
            col_m = mask[:, c]
            if not col_m.any():
                continue
            s = out.iloc[:, c]
            if pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype):
                vals = s.astype(np.float64).to_numpy(copy=True)
                vals[col_m] = np.nan
                out[out.columns[c]] = vals
            else:
                vals = s.astype(object).to_numpy(copy=True)
                vals[col_m] = None
                out[out.columns[c]] = vals
        return out
    arr = np.asarray(X, dtype=np.float32).copy()
    mask = rng.random(arr.shape) < rate
    arr[mask] = np.nan
    return arr


def _inject_noise_and_colswap(
    X: Any, pre: TabularPreprocessor, seed: int
) -> tuple[Any, Any]:
    rng = np.random.default_rng(seed)
    # ColSwap: independently shuffle every column across rows
    if isinstance(X, pd.DataFrame):
        X_swap = X.copy()
        for col in X_swap.columns:
            X_swap[col] = X_swap[col].to_numpy(copy=True)[rng.permutation(len(X_swap))]
        # NoiseDrift: add 0.75 * std Gaussian noise to numerical columns
        X_noise = X.copy()
        for c in pre.num_indices_:
            col_name = X_noise.columns[c]
            vals = X_noise[col_name].astype(np.float64).to_numpy(copy=True)
            std = float(np.nanstd(vals))
            std = std if std > 1e-8 else 1.0
            X_noise[col_name] = vals + rng.normal(0.0, 0.75 * std, size=len(vals))
        return X_noise, X_swap

    arr = np.asarray(X, dtype=np.float32)
    X_swap = arr.copy()
    for c in range(arr.shape[1]):
        X_swap[:, c] = X_swap[rng.permutation(len(X_swap)), c]
    X_noise = arr.copy()
    for c in pre.num_indices_:
        std = float(np.nanstd(arr[:, c]))
        std = std if std > 1e-8 else 1.0
        X_noise[:, c] = arr[:, c] + rng.normal(0.0, 0.75 * std, size=len(arr)).astype(np.float32)
    return X_noise, X_swap


def _fit_eval_xgb_lgbm(
    X_tr: Any,
    y_tr_orig: np.ndarray,
    X_va: Any,
    y_va_orig: np.ndarray,
    X_te: Any,
    y_te_orig: np.ndarray,
    X_te_nan: Any,
    X_te_noise: Any,
    X_te_swap: Any,
    task_type: str,
    cat_features: list[int | str] | None,
    seed: int,
) -> dict[str, Any]:
    """Train fair XGBoost & LightGBM baselines on identical preprocessed splits."""
    pre = TabularPreprocessor(cat_features=cat_features)
    pre.fit(X_tr, y_tr_orig, task_type=task_type)
    _, Xtr_raw, _ = pre.transform(X_tr)
    _, Xva_raw, _ = pre.transform(X_va)
    _, Xte_raw, _ = pre.transform(X_te)
    ytr = pre.transform_target(y_tr_orig)
    yva = pre.transform_target(y_va_orig)
    yte = pre.transform_target(y_te_orig)

    # For fair tree NaN evaluation: preserve true NaNs in X_raw slices where input was NaN
    _, Xte_nan_raw, miss_nan = pre.transform(X_te_nan)
    Xte_nan_tree = Xte_nan_raw.copy()
    for c, (s, e) in enumerate(pre.ohe_slices_):
        m_c = miss_nan[:, c]
        if m_c.any():
            Xte_nan_tree[m_c, s:e] = np.nan

    _, Xte_noise_raw, _ = pre.transform(X_te_noise)
    _, Xte_swap_raw, _ = pre.transform(X_te_swap)

    n_classes = len(pre.classes_) if pre.classes_ is not None else 1
    use_gpu = torch.cuda.is_available() and n_classes >= 20

    # ---------------- XGBoost ----------------
    t0 = time.perf_counter()
    xgb_common: dict[str, Any] = dict(
        n_estimators=1000,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=seed,
        early_stopping_rounds=50,
    )
    if use_gpu:
        xgb_common["device"] = "cuda"
    else:
        xgb_common["n_jobs"] = -1

    if pre.task_type_ == "regression":
        xgb_m = XGBRegressor(eval_metric="rmse", **xgb_common)
        xgb_m.fit(Xtr_raw, ytr, eval_set=[(Xva_raw, yva)], verbose=False)
        xgb_time = time.perf_counter() - t0
        p_clean = pre.inverse_transform_target(xgb_m.predict(Xte_raw))
        p_nan = pre.inverse_transform_target(xgb_m.predict(Xte_nan_tree))
        xgb_clean = _eval_metrics("regression", y_te_orig, p_clean, None)
        xgb_nan = _eval_metrics("regression", y_te_orig, p_nan, None)
        xgb_ood_noise = None
        xgb_ood_swap = None
    else:
        if pre.task_type_ == "multiclass":
            xgb_m = XGBClassifier(
                objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss", **xgb_common
            )
        else:
            xgb_m = XGBClassifier(eval_metric="logloss", **xgb_common)
        xgb_m.fit(Xtr_raw, ytr.astype(np.int64), eval_set=[(Xva_raw, yva.astype(np.int64))], verbose=False)
        xgb_time = time.perf_counter() - t0
        pr_clean = xgb_m.predict_proba(Xte_raw)
        pr_nan = xgb_m.predict_proba(Xte_nan_tree)
        xgb_clean = _eval_metrics(pre.task_type_, yte.astype(np.int64), np.argmax(pr_clean, axis=1), pr_clean)
        xgb_nan = _eval_metrics(pre.task_type_, yte.astype(np.int64), np.argmax(pr_nan, axis=1), pr_nan)
        # OOD via supervised uncertainty (1 - max prob) on up to 2500 rows
        m_ood = min(2500, len(Xte_raw))
        u_id = _xgb_uncertainty(pr_clean[:m_ood])
        u_noise = _xgb_uncertainty(xgb_m.predict_proba(Xte_noise_raw[:m_ood]))
        u_swap = _xgb_uncertainty(xgb_m.predict_proba(Xte_swap_raw[:m_ood]))
        y_ood = np.concatenate([np.zeros(m_ood), np.ones(m_ood)])
        xgb_ood_noise = float(roc_auc_score(y_ood, np.concatenate([u_id, u_noise])))
        xgb_ood_swap = float(roc_auc_score(y_ood, np.concatenate([u_id, u_swap])))

    # ---------------- LightGBM ----------------
    t0 = time.perf_counter()
    lgb_n_est = 1000
    lgb_lr = 0.05
    extra_lgb: dict[str, Any] = {}
    if n_classes >= 500:
        # 1000-class CPU GBDT guard: cap trees so runtime stays practical (~1-2 min)
        lgb_n_est = 80
        lgb_lr = 0.10
        extra_lgb = {"max_bin": 63, "colsample_bytree": 0.5, "num_leaves": 31}
    elif n_classes >= 50:
        lgb_n_est = 250
        lgb_lr = 0.08
        extra_lgb = {"colsample_bytree": 0.7}

    lgb_common: dict[str, Any] = dict(
        n_estimators=lgb_n_est,
        learning_rate=lgb_lr,
        num_leaves=extra_lgb.pop("num_leaves", 31),
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=extra_lgb.pop("colsample_bytree", 0.8),
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
        **extra_lgb,
    )
    callbacks = [lgb.early_stopping(stopping_rounds=50, verbose=False)]

    if pre.task_type_ == "regression":
        lgb_m = lgb.LGBMRegressor(**lgb_common)
        lgb_m.fit(Xtr_raw, ytr, eval_set=[(Xva_raw, yva)], callbacks=callbacks)
        lgb_time = time.perf_counter() - t0
        p_clean = pre.inverse_transform_target(lgb_m.predict(Xte_raw))
        p_nan = pre.inverse_transform_target(lgb_m.predict(Xte_nan_tree))
        lgb_clean = _eval_metrics("regression", y_te_orig, p_clean, None)
        lgb_nan = _eval_metrics("regression", y_te_orig, p_nan, None)
    else:
        if pre.task_type_ == "multiclass":
            lgb_m = lgb.LGBMClassifier(objective="multiclass", num_class=n_classes, **lgb_common)
        else:
            lgb_m = lgb.LGBMClassifier(objective="binary", **lgb_common)
        lgb_m.fit(
            Xtr_raw,
            ytr.astype(np.int64),
            eval_set=[(Xva_raw, yva.astype(np.int64))],
            callbacks=callbacks,
        )
        lgb_time = time.perf_counter() - t0
        pr_clean = lgb_m.predict_proba(Xte_raw)
        pr_nan = lgb_m.predict_proba(Xte_nan_tree)
        lgb_clean = _eval_metrics(pre.task_type_, yte.astype(np.int64), np.argmax(pr_clean, axis=1), pr_clean)
        lgb_nan = _eval_metrics(pre.task_type_, yte.astype(np.int64), np.argmax(pr_nan, axis=1), pr_nan)

    return {
        "xgboost": {
            "clean": xgb_clean,
            "missing_40pct": xgb_nan,
            "ood_noise_auc": xgb_ood_noise,
            "ood_colswap_auc": xgb_ood_swap,
            "fit_time_sec": round(xgb_time, 2),
        },
        "lightgbm": {
            "clean": lgb_clean,
            "missing_40pct": lgb_nan,
            "n_estimators_cap": lgb_n_est,
            "fit_time_sec": round(lgb_time, 2),
        },
    }


def benchmark_one_dataset(
    *,
    name: str,
    task_type: str,
    X_tr: Any,
    y_tr: np.ndarray,
    X_va: Any,
    y_va: np.ndarray,
    X_te: Any,
    y_te: np.ndarray,
    cat_features: list[int | str] | None,
    seed: int = 0,
) -> dict[str, Any]:
    print("=" * 78, flush=True)
    print(f"BENCHMARK: {name} | task={task_type} | train={len(X_tr)} val={len(X_va)} test={len(X_te)}", flush=True)
    print("=" * 78, flush=True)

    # 1) Fit TabJEPA pure neural (`preset="auto"`, `readout="auto"`)
    est_cls = TabJEPARegressor if task_type == "regression" else TabJEPAClassifier
    t0 = time.perf_counter()
    model = est_cls(
        preset="auto",
        readout="auto",
        cat_features=cat_features,
        random_state=seed,
        verbose=True,
    )
    model.fit(X_tr, y_tr, eval_set=(X_va, y_va))
    tabjepa_time = time.perf_counter() - t0
    print(model.explain_config(), flush=True)

    # 2) Clean test metrics + Conformal uncertainty for TabJEPA (pure neural)
    conformal_info: dict[str, float] = {}
    if task_type == "regression":
        y_pred_clean, lo90, hi90 = model.predict_interval(X_te, alpha=0.10)
        tj_clean = _eval_metrics("regression", y_te, y_pred_clean, None)
        conformal_info = {
            "conformal_90_coverage": round(float(((y_te >= lo90) & (y_te <= hi90)).mean()), 4),
            "conformal_90_avg_width": round(float((hi90 - lo90).mean()), 4),
        }
    else:
        pr_clean = model.predict_proba(X_te)
        y_pred_clean = model.predict(X_te)
        y_te_enc = model.preprocessor_.transform_target(y_te).astype(np.int64)
        tj_clean = _eval_metrics(model.preprocessor_.task_type_, y_te_enc, np.argmax(pr_clean, axis=1), pr_clean)
        pred_sets = model.predict_set(X_te, alpha=0.10)
        conformal_info = {
            "temperature": round(float(getattr(model, "temperature_", 1.0)), 4),
            "conformal_90_coverage": round(float(np.mean([yt in ps for yt, ps in zip(y_te, pred_sets)])), 4),
            "conformal_90_avg_set_size": round(float(np.mean([len(ps) for ps in pred_sets])), 3),
        }

    # 3) Reusable multi-readout hybrid (`clone_pretrained` + `fit_head` with `hybrid_xgb`) — ZERO extra pretrain!
    t_hyb = time.perf_counter()
    hyb = model.clone_pretrained()
    hyb.set_params(readout="hybrid_xgb", compute_importances=False, verbose=False)
    hyb.config_.readout = "hybrid_xgb"
    hyb.fit_head(X_tr, y_tr, eval_set=(X_va, y_va))
    hyb_time = time.perf_counter() - t_hyb
    if task_type == "regression":
        hyb_clean = _eval_metrics("regression", y_te, hyb.predict(X_te), None)
    else:
        pr_h = hyb.predict_proba(X_te)
        y_te_enc = hyb.preprocessor_.transform_target(y_te).astype(np.int64)
        hyb_clean = _eval_metrics(hyb.preprocessor_.task_type_, y_te_enc, np.argmax(pr_h, axis=1), pr_h)

    # 4) Native Superpowers on identical test split
    X_te_nan = _inject_mcar_nan_df_or_arr(X_te, rate=0.40, seed=seed + 100)
    X_te_noise, X_te_swap = _inject_noise_and_colswap(X_te, model.preprocessor_, seed=seed + 200)

    if task_type == "regression":
        tj_nan = _eval_metrics("regression", y_te, model.predict(X_te_nan), None)
    else:
        pr_nan = model.predict_proba(X_te_nan)
        y_te_enc = model.preprocessor_.transform_target(y_te).astype(np.int64)
        tj_nan = _eval_metrics(model.preprocessor_.task_type_, y_te_enc, np.argmax(pr_nan, axis=1), pr_nan)

    # Zero-label JEPA-Loc OOD on up to 2500 test rows
    m_ood = min(2500, len(X_te))
    X_te_sub = X_te.iloc[:m_ood] if isinstance(X_te, pd.DataFrame) else X_te[:m_ood]
    X_noise_sub = X_te_noise.iloc[:m_ood] if isinstance(X_te_noise, pd.DataFrame) else X_te_noise[:m_ood]
    X_swap_sub = X_te_swap.iloc[:m_ood] if isinstance(X_te_swap, pd.DataFrame) else X_te_swap[:m_ood]
    s_id = model.ood_score(X_te_sub)
    s_noise = model.ood_score(X_noise_sub)
    s_swap = model.ood_score(X_swap_sub)
    y_ood = np.concatenate([np.zeros(m_ood), np.ones(m_ood)])
    tj_ood_noise = float(roc_auc_score(y_ood, np.concatenate([s_id, s_noise])))
    tj_ood_swap = float(roc_auc_score(y_ood, np.concatenate([s_id, s_swap])))

    # Amplitude-gated representation health
    rep_health = model.representation_health(X_te_sub)

    # S²-JEPA sparse index
    model.fit_sparse_index()
    assert model.sparse_index_ is not None
    s2_sparsity = float(model.sparse_index_.sparsity_)

    # Top-3 feature importances + zero-label column diagnostics
    diag = model.column_diagnostics(X_te_sub, n_splits=6)
    top_imp = sorted(diag, key=lambda r: r.get("importance", 0.0), reverse=True)[:3]

    # 5) Fair XGBoost & LightGBM baselines on identical splits
    trees = _fit_eval_xgb_lgbm(
        X_tr=X_tr,
        y_tr_orig=y_tr,
        X_va=X_va,
        y_va_orig=y_va,
        X_te=X_te,
        y_te_orig=y_te,
        X_te_nan=X_te_nan,
        X_te_noise=X_te_noise,
        X_te_swap=X_te_swap,
        task_type=task_type,
        cat_features=cat_features,
        seed=seed,
    )

    res: dict[str, Any] = {
        "dataset": name,
        "task_type": model.preprocessor_.task_type_,
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_va)),
        "n_test": int(len(X_te)),
        "n_features": int(model.n_features_in_),
        "n_num": int(len(model.preprocessor_.num_indices_)),
        "n_cat": int(len(model.preprocessor_.cat_indices_)),
        "n_classes": int(model.profile_.n_classes),
        "auto_config": {
            "d_model": model.config_.d_model,
            "td_ratio": round(model.profile_.td_ratio(model.config_.d_model, model.config_.n_reg_tokens), 3),
            "num_embedding": model.config_.num_embedding,
            "anti_collapse": model.config_.anti_collapse,
            "use_no_dropout_reg": bool(model.config_.use_no_dropout_reg),
            "regression_loss": model.config_.regression_loss,
            "visible_weight": model.config_.visible_weight,
            "feature_suppression": model.config_.feature_suppression,
            "missing_strategy": model.config_.missing_strategy,
            "selected_readout": model.readout_name_,
            "readout_leaderboard": {k: round(v, 5) for k, v in model.readout_leaderboard_.items()},
        },
        "tabjepa_pure": {
            "clean": tj_clean,
            "missing_40pct": tj_nan,
            "uncertainty_conformal": conformal_info,
            "ood_noise_auc": round(tj_ood_noise, 4),
            "ood_colswap_auc": round(tj_ood_swap, 4),
            "representation_health": {
                "dead_dims_pct": round(float(rep_health["dead_dims_pct"]), 4),
                "gated_rankme": round(float(rep_health["gated_rankme"]), 2),
                "amplitude_collapsed": bool(rep_health["amplitude_collapsed"]),
            },
            "s2_sparsity": round(s2_sparsity, 4),
            "pretrain_time_sec": round(model.pretrain_time_sec_, 2),
            "total_time_sec": round(tabjepa_time, 2),
            "top3_features": [
                {
                    "column": r["column"],
                    "importance": round(r.get("importance", 0.0), 4),
                    "predictability": round(r["predictability"], 4),
                }
                for r in top_imp
            ],
        },
        "tabjepa_hybrid": {
            "clean": hyb_clean,
            "head_only_time_sec": round(hyb_time, 2),
        },
        **trees,
    }

    if task_type == "regression":
        print(
            f"==> {name}: TabJEPA={tj_clean['rmse']:.4f} | Hyb={hyb_clean['rmse']:.4f} | "
            f"XGB={trees['xgboost']['clean']['rmse']:.4f} | LGBM={trees['lightgbm']['clean']['rmse']:.4f} | "
            f"40%NaN TJ={tj_nan['rmse']:.4f} vs XGB={trees['xgboost']['missing_40pct']['rmse']:.4f} | "
            f"OOD Noise={tj_ood_noise:.4f} Swap={tj_ood_swap:.4f}",
            flush=True,
        )
    else:
        auc_s = (
            f" (AUC TJ={tj_clean['roc_auc']:.4f} Hyb={hyb_clean['roc_auc']:.4f} "
            f"XGB={trees['xgboost']['clean']['roc_auc']:.4f} LGBM={trees['lightgbm']['clean']['roc_auc']:.4f})"
            if "roc_auc" in tj_clean
            else ""
        )
        print(
            f"==> {name}: TabJEPA={tj_clean['accuracy']*100:.2f}% | Hyb={hyb_clean['accuracy']*100:.2f}% | "
            f"XGB={trees['xgboost']['clean']['accuracy']*100:.2f}% | LGBM={trees['lightgbm']['clean']['accuracy']*100:.2f}%{auc_s} | "
            f"40%NaN TJ={tj_nan['accuracy']*100:.2f}% vs XGB={trees['xgboost']['missing_40pct']['accuracy']*100:.2f}% | "
            f"OOD Noise={tj_ood_noise:.4f} Swap={tj_ood_swap:.4f}",
            flush=True,
        )
    return res


def run_standard6(data_dir: Path, datasets: list[str], seed: int) -> None:
    out_path = RESULTS_DIR / "bench_standard6.json"
    existing: dict[str, Any] = (
        json.loads(out_path.read_text())
        if out_path.exists()
        else {"suite": "standard6", "seed": seed, "datasets": {}}
    )
    existing["tabjepa_version"] = TABJEPA_VERSION

    for name in datasets:
        z = np.load(data_dir / f"{name}.npz", allow_pickle=True)
        task_raw = str(z["task_type"].item())
        task_type = "regression" if task_raw == "regression" else ("multiclass" if task_raw == "multi_class" else "binary")
        cats = z["cat_features"].tolist()
        y_tr = z["y_train"] if task_type == "regression" else z["y_train"].astype(np.int64)
        y_va = z["y_val"] if task_type == "regression" else z["y_val"].astype(np.int64)
        y_te = z["y_test"] if task_type == "regression" else z["y_test"].astype(np.int64)

        res = benchmark_one_dataset(
            name=name,
            task_type=task_type,
            X_tr=z["X_train"],
            y_tr=y_tr,
            X_va=z["X_val"],
            y_va=y_va,
            X_te=z["X_test"],
            y_te=y_te,
            cat_features=cats if len(cats) > 0 else None,
            seed=seed,
        )
        existing["datasets"][name] = res
        _atomic_save_json(out_path, existing)


def run_unseen(datasets: list[str], seed: int) -> None:
    out_path = RESULTS_DIR / "bench_unseen.json"
    existing: dict[str, Any] = (
        json.loads(out_path.read_text())
        if out_path.exists()
        else {"suite": "unseen", "seed": seed, "datasets": {}}
    )
    existing["tabjepa_version"] = TABJEPA_VERSION

    specs: dict[str, tuple[int, str]] = {
        "bank-marketing": (1461, "binary"),
        "credit-default": (42477, "binary"),
        "diamonds": (42225, "regression"),
    }

    for name in datasets:
        did, task_type = specs[name]
        ds = fetch_openml(data_id=did, as_frame=True)
        X_df = ds.data.copy()
        y_raw = ds.target.to_numpy()
        if task_type == "regression":
            y_arr = y_raw.astype(np.float32)
            strat1 = None
        else:
            # Map arbitrary binary category labels cleanly to 0/1
            uniq = np.unique(y_raw)
            pos_label = uniq[-1]
            y_arr = (y_raw == pos_label).astype(np.int64)
            strat1 = y_arr

        # Deterministic 70% train / 15% val / 15% test split
        idx = np.arange(len(X_df))
        tr_idx, tmp_idx = train_test_split(idx, test_size=0.30, random_state=seed, stratify=strat1)
        strat2 = y_arr[tmp_idx] if task_type != "regression" else None
        va_idx, te_idx = train_test_split(tmp_idx, test_size=0.50, random_state=seed, stratify=strat2)

        res = benchmark_one_dataset(
            name=name,
            task_type=task_type,
            X_tr=X_df.iloc[tr_idx].reset_index(drop=True),
            y_tr=y_arr[tr_idx],
            X_va=X_df.iloc[va_idx].reset_index(drop=True),
            y_va=y_arr[va_idx],
            X_te=X_df.iloc[te_idx].reset_index(drop=True),
            y_te=y_arr[te_idx],
            cat_features=None,  # Pure automatic DataFrame schema detection!
            seed=seed,
        )
        res["openml_data_id"] = did
        existing["datasets"][name] = res
        _atomic_save_json(out_path, existing)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark TabJEPA vs XGBoost & LightGBM.")
    ap.add_argument("--suite", choices=["standard6", "unseen"], required=True)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.suite == "standard6":
        if args.data_dir is None:
            raise ValueError("--data-dir is required for --suite standard6")
        ds_list = args.datasets or ["california", "adult", "helena", "higgs", "jannis", "aloi"]
        run_standard6(args.data_dir, ds_list, seed=args.seed)
    else:
        ds_list = args.datasets or ["bank-marketing", "credit-default", "diamonds"]
        run_unseen(ds_list, seed=args.seed)


if __name__ == "__main__":
    main()
