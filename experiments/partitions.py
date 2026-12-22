"""Comparison on fresh random partitions: one job per dataset, partition and model family.

Usage:
  partitions.py xgb <dataset> <partition> [--trials N --threads N]
  partitions.py net <dataset> <partition> [--v02 | --blend]
Every partition gets its own tuning, preprocessing, pretraining, calibration and missing cells. The net
side goes through the public API: `readout="masked_auto"`, then (`--v02`) the v0.2 `readout="auto"` on
the same pretrained backbone. Two XGBoost models are tuned separately: on complete data (`tuned`) and on
data plus a copy with 40% missing cells (`tuned_nanaug`).
"""

from __future__ import annotations

import argparse
import fcntl
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import tabjepa  # noqa: E402

assert Path(tabjepa.__file__).is_relative_to(HERE.parent / "src")
import numpy as np  # noqa: E402
from common import RES, apply_mask, mcar_mask, save, score  # noqa: E402
from data import load  # noqa: E402
from gbdt_baselines import DEFAULT, sample_cfg  # noqa: E402

from tabjepa.preprocess import TabularPreprocessor  # noqa: E402

SEEDS = {"train": 7, "va_nan": 8, "nan": 100}  # missing cells also change with the partition


def mask(n: int, cols: int, which: str, part: int) -> np.ndarray:
    return mcar_mask(n, cols, SEEDS[which] + 1000 * part)


def run_xgb(a: argparse.Namespace, d: dict, name: str) -> None:
    from xgboost import XGBClassifier, XGBRegressor

    pre = TabularPreprocessor(cat_features=d["cat"]).fit(d["X"][0], d["y"][0], task_type=d["task"])
    X, y = [pre.transform(x)[1] for x in d["X"]], [pre.transform_target(t) for t in d["y"]]
    reg = pre.task_type_ == "regression"
    if not reg:
        y = [t.astype(np.int64) for t in y]

    def nanify(M: np.ndarray, which: str) -> np.ndarray:
        M, hide = M.copy(), mask(len(M), len(pre.ohe_slices_), which, a.partition)
        for c, (s, e) in enumerate(pre.ohe_slices_):
            M[hide[:, c], s:e] = np.nan
        return M

    sets = {"va": X[1], "va_nan": nanify(X[1], "va_nan"), "te": X[2], "nan": nanify(X[2], "nan")}
    clean = (X[0], y[0], X[1], y[1])
    aug = (np.concatenate([X[0], nanify(X[0], "train")]), np.concatenate([y[0], y[0]]),
           np.concatenate([X[1], sets["va_nan"]]), np.concatenate([y[1], y[1]]))
    metric = "rmse" if reg else "logloss" if pre.task_type_ == "binary" else "mlogloss"
    res, preds, t0 = {"dataset": a.dataset, "partition": a.partition, "trials": a.trials}, {}, time.perf_counter()
    for tag, (Xt, yt, Xv, yv) in (("tuned", clean), ("tuned_nanaug", aug)):
        rng, best = np.random.default_rng(a.partition), (float("inf"), None, None)
        for i in range(a.trials + 1):
            cfg = DEFAULT if i == 0 else sample_cfg(rng)
            m = (XGBRegressor if reg else XGBClassifier)(
                n_estimators=3000, tree_method="hist", early_stopping_rounds=50, random_state=a.partition,
                n_jobs=a.threads, eval_metric=metric, **cfg).fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
            if m.best_score < best[0]:
                best = (float(m.best_score), cfg, m)
        P = {k: best[2].predict(M) if reg else best[2].predict_proba(M) for k, M in sets.items()}
        preds |= {f"{tag}_{k}": v for k, v in P.items()}
        res[tag] = {"cfg": best[1], "clean": score(P["te"], y[2], reg, pre.y_std_), "nan40": score(P["nan"], y[2], reg, pre.y_std_)}
        print("OK xgb", a.dataset, a.partition, tag, res[tag]["clean"], res[tag]["nan40"], f"{time.perf_counter() - t0:.0f}s", flush=True)
    save("partitions", name, res | {"seconds": time.perf_counter() - t0}, preds)


def run_net(a: argparse.Namespace, d: dict, name: str) -> None:
    reg = d["task"] == "regression"
    m = (tabjepa.TabJEPARegressor if reg else tabjepa.TabJEPAClassifier)(
        readout="masked_auto", cat_features=d["cat"], random_state=a.partition, compute_importances=False)
    todo = ("masked_blend",) if a.blend else ("masked_auto", "auto") if a.v02 else ("masked_auto",)
    for readout in todo:
        f = f"{name}_{readout}"
        if (RES / "partitions" / f"{f}.json").exists():
            continue
        t0, ev = time.perf_counter(), (d["X"][1], d["y"][1])
        if hasattr(m, "preprocessor_"):
            m.readout = readout
            m.fit_head(d["X"][0], d["y"][0], eval_set=ev)
        else:
            m.readout = readout
            m.fit(d["X"][0], d["y"][0], eval_set=ev)
        sec, pre = time.perf_counter() - t0, m.preprocessor_
        cols = pre.n_features_in_
        sets = {"va": d["X"][1], "te": d["X"][2],
                "va_nan": apply_mask(d["X"][1], mask(len(d["X"][1]), cols, "va_nan", a.partition)),
                "nan": apply_mask(d["X"][2], mask(len(d["X"][2]), cols, "nan", a.partition))}
        P = {k: pre.transform_target(m.predict(M)) if reg else m.predict_proba(M) for k, M in sets.items()}
        y = pre.transform_target(d["y"][2]) if reg else pre.transform_target(d["y"][2]).astype(np.int64)
        res = {"dataset": a.dataset, "partition": a.partition, "readout": m.readout_name_, "weight": getattr(m.readout_model_, "weight", None), "leaderboard": m.readout_leaderboard_,
               "clean": score(P["te"], y, reg, pre.y_std_), "nan40": score(P["nan"], y, reg, pre.y_std_), "seconds": sec}
        save("partitions", f, res, P)
        print("OK net", a.dataset, a.partition, readout, m.readout_name_, res["clean"], res["nan40"], f"{sec:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["xgb", "net"])
    ap.add_argument("dataset")
    ap.add_argument("partition", type=int)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--v02", action="store_true")
    ap.add_argument("--blend", action="store_true", help="net: train readout=masked_blend end to end instead")
    a = ap.parse_args()
    name = f"{a.dataset}_p{a.partition}_{a.kind}"
    (RES / "partitions").mkdir(parents=True, exist_ok=True)
    lock = open(RES / "partitions" / f"{name}.lock", "w")  # one run per job; later callers reuse it
    fcntl.flock(lock, fcntl.LOCK_EX)
    if a.kind == "xgb" and (RES / "partitions" / f"{name}.json").exists():
        return
    d = load(a.dataset, a.partition)
    (run_xgb if a.kind == "xgb" else run_net)(a, d, name)


if __name__ == "__main__":
    main()
