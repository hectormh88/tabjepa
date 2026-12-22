"""Blend the neural model with XGBoost (weight fitted on validation) and compare by paired bootstrap on test."""

from __future__ import annotations

import json
import sys

import numpy as np
from common import RES, save, score
from data import load

from tabjepa.preprocess import TabularPreprocessor


def losses(p: np.ndarray, y: np.ndarray, reg: bool) -> np.ndarray:
    if reg:
        return (p - y) ** 2
    p = np.clip(p.astype(np.float64), 1e-7, 1.0)
    return -np.log((p / p.sum(1, keepdims=True))[np.arange(len(y)), y])


def boot(a: np.ndarray, b: np.ndarray, n: int = 2000) -> tuple[float, float, float]:
    """Mean loss difference a - b with a 95% paired bootstrap interval (negative favours a)."""
    d, r = a - b, np.random.default_rng(0)
    m = d[r.integers(0, len(d), (n, len(d)))].mean(1) if len(d) < 12000 else \
        np.array([d[r.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return float(d.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


variant, xgb_tag, datasets = sys.argv[1], sys.argv[2], sys.argv[3:]
for ds in datasets:
    d = load(ds)
    pre = TabularPreprocessor(cat_features=d["cat"]).fit(d["X"][0].iloc[:50] if hasattr(d["X"][0], "iloc") else d["X"][0][:50])
    pre.fit_target(d["y"][0], d["task"])
    reg = d["task"] == "regression"
    y = [pre.transform_target(t) if reg else pre.transform_target(t).astype(np.int64) for t in d["y"]]
    G = np.load(RES / "gbdt" / f"{ds}_preds.npz")
    acc: dict[str, list] = {}
    L: dict[str, list] = {}
    ws = []
    for f in sorted((RES / "lab").glob(f"{ds}_s?_{variant}_preds.npz")):
        s = int(f.name[len(ds) + 2])
        N = np.load(f)
        X = {k: G[f"{xgb_tag}_{k}{s}"] for k in ("va", "va_nan", "te", "nan")}
        for va, te in (("va", "te"), ("va_nan", "nan")):
            grid = np.linspace(0, 1, 21)
            w = grid[int(np.argmin([losses(g * N[va] + (1 - g) * X[va], y[1], reg).mean() for g in grid]))]
            if te == "te":
                ws.append(round(float(w), 2))
            for name, p in (("neural", N[te]), ("xgb", X[te]), ("blend", w * N[te] + (1 - w) * X[te])):
                acc.setdefault(f"{name}_{te}", []).append(score(p, y[2], reg, pre.y_std_))
                L.setdefault(f"{name}_{te}", []).append(losses(p, y[2], reg))
    if not acc:
        continue
    out = {"dataset": ds, "variant": variant, "xgb": xgb_tag, "n_seeds": len(ws), "w_neural": ws,
           "metrics": {k: {q: float(np.mean([r[q] for r in v])) for q in v[0]} for k, v in acc.items()}}
    mean = {k: np.mean(v, axis=0) for k, v in L.items()}
    for te in ("te", "nan"):
        for m in ("neural", "blend"):
            out[f"{m}_minus_xgb_{te}"] = boot(mean[f"{m}_{te}"], mean[f"xgb_{te}"])
    save("blend", f"{ds}_{variant}_vs_{xgb_tag}", out)
    print(json.dumps({k: v for k, v in out.items() if k != "metrics"}))
    print("   ", {k: {q: round(x, 4) for q, x in v.items()} for k, v in out["metrics"].items()})
