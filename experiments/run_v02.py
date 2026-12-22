"""Reference: unmodified tabjepa v0.2 (`preset=auto`, `readout=auto`), one dataset and seed."""

from __future__ import annotations

import fcntl
import sys
import time
from pathlib import Path

import numpy as np
from common import RES, apply_mask, mcar_mask, save, score
from data import load

from tabjepa import TabJEPAClassifier, TabJEPARegressor

ds, seed, cache = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
cache.mkdir(parents=True, exist_ok=True)
lock = open(cache / f"{ds}_s{seed}.lock", "w")  # one run per dataset and seed; later callers reuse it
fcntl.flock(lock, fcntl.LOCK_EX)
if (cache / f"{ds}_s{seed}.tjepa").exists() and (RES / "v02" / f"{ds}_s{seed}.json").exists():
    sys.exit(0)
d = load(ds)
reg = d["task"] == "regression"
t0 = time.perf_counter()
m = (TabJEPARegressor if reg else TabJEPAClassifier)(
    cat_features=d["cat"], random_state=seed, compute_importances=False)
m.fit(d["X"][0], d["y"][0], eval_set=(d["X"][1], d["y"][1]))
sec = time.perf_counter() - t0
pre = m.preprocessor_
y = [pre.transform_target(t) if reg else pre.transform_target(t).astype(np.int64) for t in d["y"]]
f = (lambda X: pre.transform_target(m.predict(X))) if reg else m.predict_proba
Xn = apply_mask(d["X"][2], mcar_mask(len(d["X"][2]), pre.n_features_in_, 100))
P = {"va": f(d["X"][1]), "te": f(d["X"][2]), "nan": f(Xn)}
res = {"dataset": ds, "seed": seed, "readout": m.readout_name_, "leaderboard": m.readout_leaderboard_,
       "clean": score(P["te"], y[2], reg, pre.y_std_), "nan40": score(P["nan"], y[2], reg, pre.y_std_),
       "pretrain_sec": m.pretrain_time_sec_, "fit_sec": sec}
save("v02", f"{ds}_s{seed}", res, P)
m.save_model(str(cache / f"{ds}_s{seed}.tjepa"))
print("OK", ds, seed, m.readout_name_, res["clean"], res["nan40"], f"{sec:.0f}s", flush=True)
