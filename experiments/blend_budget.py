"""XGBoost half of `readout="masked_blend"` on the fresh partitions, with the library's own code.

Usage: blend_budget.py <dataset> <partition>
Saves its predictions so the blend with the stored `masked_auto` predictions can be scored without
training the network again. The stored `t5_*` predictions belong to a discarded variant that kept the best of five
random configurations: 0.14 points better on validation on average, 3 to 8 times slower.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from common import save
from data import load
from partitions import mask

from tabjepa.preprocess import TabularPreprocessor
from tabjepa.readout import _fit_nan_aware_xgb, _hide_raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("partition", type=int)
    a = ap.parse_args()
    d, p = load(a.dataset, a.partition), a.partition
    pre = TabularPreprocessor(cat_features=d["cat"]).fit(d["X"][0], d["y"][0], task_type=d["task"])
    views = [pre.transform(x)[1:] for x in d["X"]]  # (tree features, missing mask)
    y = [pre.transform_target(t) for t in d["y"]]
    reg, sl = pre.task_type_ == "regression", pre.ohe_slices_

    def both(i: int, seed: int) -> np.ndarray:  # the rows plus a copy with 40% hidden cells, as in fit_masked_blend
        X, m = views[i]
        extra = m | (np.random.default_rng(seed).random(m.shape) < 0.4)
        return np.concatenate([_hide_raw(X, m, sl), _hide_raw(X, extra, sl)])

    tr, va = both(0, p + 7), both(1, p + 8)
    sets = {"va": _hide_raw(*views[1], sl), "te": _hide_raw(*views[2], sl),
            "va_nan": _hide_raw(views[1][0], views[1][1] | mask(len(y[1]), len(sl), "va_nan", p), sl),
            "nan": _hide_raw(views[2][0], views[2][1] | mask(len(y[2]), len(sl), "nan", p), sl)}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res: dict = {"dataset": a.dataset, "partition": p}
    t0 = time.perf_counter()
    m = _fit_nan_aware_xgb(tr, np.concatenate([y[0], y[0]]), va, np.concatenate([y[1], y[1]]), pre.task_type_, p, dev, None, None)
    res["t1"] = {"seconds": time.perf_counter() - t0, "val": float(m.best_score)}
    preds = {f"t1_{k}": m.predict(X) if reg else m.predict_proba(X) for k, X in sets.items()}
    print("OK", a.dataset, p, res["t1"], flush=True)
    save("blend_budget", f"{a.dataset}_p{p}", res, preds)


if __name__ == "__main__":
    main()
