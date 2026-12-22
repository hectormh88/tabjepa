"""Shared dataset loading for the experimental branch (same splits as benchmarks/run_benchmarks.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

STD_DIR = Path(__file__).resolve().parents[2] / "t-jepa-sadl/exp_v02/cached_standard6"
OPENML = {"bank-marketing": (1461, "binary"), "credit-default": (42477, "binary"), "diamonds": (42225, "regression")}


def partition(y: np.ndarray, n_va: int, n_te: int, seed: int, stratified: bool) -> list[np.ndarray]:
    """Disjoint train/val/test indices covering every row."""
    tr, tmp = train_test_split(np.arange(len(y)), test_size=n_va + n_te, random_state=seed,
                               stratify=y if stratified else None)
    va, te = train_test_split(tmp, test_size=n_te, random_state=seed, stratify=y[tmp] if stratified else None)
    return [tr, va, te]


def load(name: str, split_seed: int = 0) -> dict:
    """Return raw train/val/test splits.

    `split_seed=0` is the split of the README benchmark. Any other seed pools all rows of the dataset and
    draws a new random split of the same sizes (stratified by class in classification).
    """
    if name not in OPENML:
        z = np.load(STD_DIR / f"{name}.npz", allow_pickle=True)
        raw = str(z["task_type"].item())
        task = {"regression": "regression", "multi_class": "multiclass"}.get(raw, "binary")
        cast = (lambda a: a) if task == "regression" else (lambda a: a.astype(np.int64))
        cats = z["cat_features"].tolist()
        Xs, ys = ([z[f"{k}_{s}"] for s in ("train", "val", "test")] for k in "Xy")
        ys = [cast(t) for t in ys]
        if split_seed != 0:
            n_va, n_te, X, y = len(ys[1]), len(ys[2]), np.concatenate(Xs), np.concatenate(ys)
            parts = partition(y, n_va, n_te, split_seed, task != "regression")
            Xs, ys = [X[i] for i in parts], [y[i] for i in parts]
        return dict(task=task, cat=cats or None, X=Xs, y=ys)
    did, task = OPENML[name]
    ds = fetch_openml(data_id=did, as_frame=True)
    X, y = ds.data.copy(), ds.target.to_numpy()
    if task == "regression":
        y, strat = y.astype(np.float32), None
    else:
        y = (y == np.unique(y)[-1]).astype(np.int64)
        strat = y
    tr, tmp = train_test_split(np.arange(len(X)), test_size=0.30, random_state=split_seed, stratify=strat)
    va, te = train_test_split(tmp, test_size=0.50, random_state=split_seed,
                              stratify=None if strat is None else y[tmp])
    return dict(task=task, cat=None, X=[X.iloc[i].reset_index(drop=True) for i in (tr, va, te)],
                y=[y[i] for i in (tr, va, te)])
