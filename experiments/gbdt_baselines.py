"""Fair XGBoost baselines: README default, validation-tuned, and NaN-augmented; saves test predictions."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from data import load
from sklearn.metrics import accuracy_score, log_loss, root_mean_squared_error
from xgboost import XGBClassifier, XGBRegressor

from tabjepa.preprocess import TabularPreprocessor

OUT = Path(__file__).parent / "results" / "gbdt"
DEFAULT = dict(max_depth=5, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8)


def sample_cfg(rng: np.random.Generator) -> dict:
    return dict(max_depth=int(rng.integers(3, 10)), learning_rate=float(10 ** rng.uniform(-1.6, -0.8)),
                subsample=float(rng.uniform(0.6, 1.0)), colsample_bytree=float(rng.uniform(0.4, 1.0)),
                min_child_weight=float(10 ** rng.uniform(0, 1.7)), reg_lambda=float(10 ** rng.uniform(-1, 1.3)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    d = load(a.dataset)
    pre = TabularPreprocessor(cat_features=d["cat"]).fit(d["X"][0], d["y"][0], task_type=d["task"])
    X = [pre.transform(x)[1] for x in d["X"]]
    y = [pre.transform_target(t) for t in d["y"]]
    reg = pre.task_type_ == "regression"
    if not reg:
        y = [t.astype(np.int64) for t in y]

    def nanify(M: np.ndarray, seed: int) -> np.ndarray:
        """MCAR 40% at the *column* level: all one-hot cells of a hidden column become NaN."""
        r, M = np.random.default_rng(seed), M.copy()
        for s, e in pre.ohe_slices_:
            M[r.random(len(M)) < 0.4, s:e] = np.nan
        return M

    def fit(cfg: dict, seed: int, Xt: np.ndarray, yt: np.ndarray, Xv: np.ndarray, yv: np.ndarray):
        kw = dict(n_estimators=3000, tree_method="hist", early_stopping_rounds=50, random_state=seed,
                  device=a.device, n_jobs=a.threads, **cfg)
        m = XGBRegressor(eval_metric="rmse", **kw) if reg else XGBClassifier(
            eval_metric="logloss" if pre.task_type_ == "binary" else "mlogloss", **kw)
        return m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)

    def pred(m, M: np.ndarray) -> np.ndarray:
        return m.predict(M) if reg else m.predict_proba(M)

    def score(p: np.ndarray, t: np.ndarray) -> dict:
        if reg:
            return {"rmse": float(root_mean_squared_error(t, p) * pre.y_std_)}
        return {"acc": float(accuracy_score(t, p.argmax(1))), "logloss": float(log_loss(t, p, labels=range(p.shape[1])))}

    t0, rng, trials = time.perf_counter(), np.random.default_rng(0), []
    prev = OUT / f"{a.dataset}.json"
    if a.reuse and prev.exists():  # refit with the configuration already selected on validation
        old = json.loads(prev.read_text())
        a.trials, trials = old["n_trials"], [(0.0, 0, old["best_cfg"])]
    for i in range(0 if trials else a.trials + 1):
        cfg = DEFAULT if i == 0 else sample_cfg(rng)
        trials.append((float(fit(cfg, 0, X[0], y[0], X[1], y[1]).best_score), i, cfg))
    best = min(trials)[2]  # chosen on validation only
    Xte_nan, Xva_nan = nanify(X[2], 100), nanify(X[1], 8)
    Xa, ya = np.concatenate([X[0], nanify(X[0], 7)]), np.concatenate([y[0], y[0]])
    Xva, yva = np.concatenate([X[1], Xva_nan]), np.concatenate([y[1], y[1]])
    res, preds = {"dataset": a.dataset, "best_cfg": best, "n_trials": a.trials}, {}
    for tag, cfg, aug in (("default", DEFAULT, 0), ("tuned", best, 0), ("tuned_nanaug", best, 1)):
        rows = []
        for seed in range(3):
            m = fit(cfg, seed, *((Xa, ya, Xva, yva) if aug else (X[0], y[0], X[1], y[1])))
            P = {"va": pred(m, X[1]), "va_nan": pred(m, Xva_nan), "te": pred(m, X[2]), "nan": pred(m, Xte_nan)}
            preds.update({f"{tag}_{k}{seed}": v for k, v in P.items()})
            rows.append({"clean": score(P["te"], y[2]), "nan40": score(P["nan"], y[2])})
        res[tag] = rows
        means = {k: {q: round(float(np.mean([r[k][q] for r in rows])), 4) for q in rows[0][k]} for k in rows[0]}
        print(f"{a.dataset:15s} {tag:13s} {means}", flush=True)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.dataset}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / f"{a.dataset}_preds.npz", **preds)
    print(f"{a.dataset} DONE {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
