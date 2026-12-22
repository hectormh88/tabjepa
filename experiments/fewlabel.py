"""Few labels + many unlabelled rows: does JEPA pretraining help where it should?

Usage: fewlabel.py <cache dir> <budgets, e.g. 500,2000> <dataset...>
The backbone is pretrained on every training row without labels; only `budget` labelled rows are
available for everything else (80% fit, 20% early stopping and tuning). Methods:
  jepa_masked / scratch_masked : `masked_tabm` from the pretrained / untrained encoder
  jepa_frozen                  : v0.2 `frozen_tabm` head on frozen embeddings
  xgb_default / xgb_tuned      : README configuration / 20-trial random search
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import tabjepa  # noqa: E402

assert Path(tabjepa.__file__).is_relative_to(HERE.parent / "src")
import numpy as np  # noqa: E402
from common import RES, score  # noqa: E402
from data import load  # noqa: E402
from gbdt_baselines import DEFAULT, sample_cfg  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from xgboost import XGBClassifier, XGBRegressor  # noqa: E402

from tabjepa.preprocess import TabularPreprocessor  # noqa: E402

take = lambda X, i: X.iloc[i].reset_index(drop=True) if hasattr(X, "iloc") else X[i]  # noqa: E731


def main() -> None:
    cache, budgets, datasets = Path(sys.argv[1]), [int(b) for b in sys.argv[2].split(",")], sys.argv[3:]
    (RES / "fewlabel").mkdir(parents=True, exist_ok=True)
    for ds in datasets:
        d = load(ds)
        reg = d["task"] == "regression"
        cls = tabjepa.TabJEPARegressor if reg else tabjepa.TabJEPAClassifier
        X, y = d["X"], [np.asarray(t) for t in d["y"]]
        jepa = cls.load_model(str(cache / f"{ds}_s0.tjepa"))
        raw = cls(pretrain_epochs=0, random_state=0, cat_features=d["cat"], compute_importances=False).pretrain(X[0])
        shapes = [{k: v.shape for k, v in m.target_encoder_.state_dict().items()} for m in (jepa, raw)]
        assert shapes[0] == shapes[1], "pretrained and untrained encoders must share the architecture"
        pre = TabularPreprocessor(cat_features=d["cat"]).fit(X[0], y[0], task_type=d["task"])
        F0, Fte, y_te = pre.transform(X[0])[1], pre.transform(X[2])[1], pre.transform_target(y[2])
        y0 = pre.transform_target(y[0])
        if not reg:
            y0, y_te = y0.astype(np.int64), y_te.astype(np.int64)
        for n in budgets:
            for r in range(3):
                f = RES / "fewlabel" / f"{ds}_n{n}_r{r}.json"
                if f.exists():
                    continue
                strat = None if reg else y0
                pool = train_test_split(np.arange(len(y0)), train_size=n, random_state=r, stratify=strat)[0]
                tr, va = train_test_split(pool, test_size=0.2, random_state=r, stratify=None if reg else y0[pool])
                res: dict = {"dataset": ds, "n_labels": n, "repeat": r}
                for name, m, readout in (("jepa_masked", jepa, "masked_tabm"), ("scratch_masked", raw, "masked_tabm"),
                                         ("jepa_frozen", jepa, "frozen_tabm")):
                    t = time.perf_counter()
                    m.readout, m.random_state = readout, r
                    m.fit_head(take(X[0], tr), y[0][tr], eval_set=(take(X[0], va), y[0][va]))
                    if reg:
                        res[name] = {"rmse": float(np.sqrt(np.mean((m.predict(X[2]) - y[2]) ** 2)))}
                    else:
                        assert len(m.classes_) == len(pre.classes_)
                        res[name] = score(m.predict_proba(X[2]), y_te, False)
                    res[name] |= {"val_loss": m.readout_leaderboard_[readout], "sec": time.perf_counter() - t}

                def fit(cfg: dict):
                    kw = dict(n_estimators=3000, tree_method="hist", early_stopping_rounds=50, random_state=r,
                              n_jobs=4, **cfg)
                    metric = "rmse" if reg else "logloss" if pre.task_type_ == "binary" else "mlogloss"
                    g = (XGBRegressor if reg else XGBClassifier)(eval_metric=metric, **kw)
                    return g.fit(F0[tr], y0[tr], eval_set=[(F0[va], y0[va])], verbose=False)

                rng, trials = np.random.default_rng(r), []
                for i in range(21):
                    g = fit(DEFAULT if i == 0 else sample_cfg(rng))
                    trials.append((float(g.best_score), i, g))
                for name, g in (("xgb_default", trials[0][2]), ("xgb_tuned", min(trials, key=lambda t: t[:2])[2])):
                    res[name] = score(g.predict(Fte) if reg else g.predict_proba(Fte), y_te, reg, pre.y_std_)
                f.write_text(json.dumps(res, indent=1))
                k = "rmse" if reg else "logloss"
                print("OK few", ds, n, r, {a: round(v[k], 4) for a, v in res.items() if isinstance(v, dict)},
                      {a: round(v["sec"]) for a, v in res.items() if isinstance(v, dict) and "sec" in v}, flush=True)


if __name__ == "__main__":
    main()
