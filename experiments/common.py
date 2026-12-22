"""Metrics, column-level MCAR masks and result IO shared by the experiment scripts."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, log_loss, root_mean_squared_error

RES = Path(__file__).parent / "results"

# Optional pin: a local `.frozen_src` file holding the path of a tabjepa source copy to import instead.
_PIN = Path(__file__).parent / ".frozen_src"
if _PIN.exists():
    sys.path.insert(0, _PIN.read_text().strip())


def mcar_mask(n: int, n_cols: int, seed: int, rate: float = 0.4) -> np.ndarray:
    """Same draw order as gbdt_baselines.nanify, so every model sees identical missing cells."""
    r = np.random.default_rng(seed)
    return np.stack([r.random(n) < rate for _ in range(n_cols)], axis=1)


def apply_mask(X: Any, mask: np.ndarray) -> Any:
    if not hasattr(X, "iloc"):
        out = np.asarray(X, dtype=np.float32).copy()
        out[mask] = np.nan
        return out
    out = X.copy()
    for c, name in enumerate(out.columns):
        out[name] = out[name].astype(object).where(~mask[:, c], None) if out[name].dtype.kind not in "iuf" \
            else out[name].astype(np.float64).where(~mask[:, c], np.nan)
    return out


def score(p: np.ndarray, y_enc: np.ndarray, reg: bool, y_std: float = 1.0) -> dict[str, float]:
    if reg:
        return {"rmse": float(root_mean_squared_error(y_enc, p) * y_std)}
    p = np.clip(p.astype(np.float64), 1e-7, 1.0)
    p = p / p.sum(1, keepdims=True)
    return {"acc": float(accuracy_score(y_enc, p.argmax(1))),
            "logloss": float(log_loss(y_enc, p, labels=range(p.shape[1])))}


def save(kind: str, name: str, payload: dict, preds: dict[str, np.ndarray] | None = None) -> None:
    (RES / kind).mkdir(parents=True, exist_ok=True)
    (RES / kind / f"{name}.json").write_text(json.dumps(payload, indent=1))
    if preds:
        np.savez_compressed(RES / kind / f"{name}_preds.npz", **preds)
