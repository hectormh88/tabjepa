"""Checks that the missing-aware readouts in src/tabjepa reproduce the lab numbers through the public API.

Usage: check_library.py <dataset> <seed> [cached v0.2 model] [readout]
  without a cached model the encoder is not pretrained (`pretrain_epochs=0`, i.e. `scratch`).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import tabjepa  # noqa: E402  (must win over the frozen copy that `common` may add)

assert Path(tabjepa.__file__).is_relative_to(HERE.parent / "src")
import numpy as np  # noqa: E402
from common import RES, apply_mask, mcar_mask  # noqa: E402
from data import load  # noqa: E402
from sklearn.metrics import accuracy_score, log_loss, root_mean_squared_error  # noqa: E402


def main() -> None:
    ds, seed = sys.argv[1], int(sys.argv[2])
    d = load(ds)
    reg = d["task"] == "regression"
    cls = tabjepa.TabJEPARegressor if reg else tabjepa.TabJEPAClassifier
    readout = sys.argv[4] if len(sys.argv) > 4 else "masked_tabm"
    t0 = time.perf_counter()
    ev = (d["X"][1], d["y"][1])
    if len(sys.argv) > 3:
        m = cls.load_model(sys.argv[3])
        m.readout, m.random_state = readout, seed
        m.fit_head(d["X"][0], d["y"][0], eval_set=ev)
    else:
        m = cls(readout="masked_tabm", pretrain_epochs=0, random_state=seed, cat_features=d["cat"],
                compute_importances=False)
        m.fit(d["X"][0], d["y"][0], eval_set=ev)
    sec = time.perf_counter() - t0
    out = {"dataset": ds, "seed": seed, "init": "jepa" if len(sys.argv) > 3 else "scratch", "fit_sec": sec,
           "readout": m.readout_name_, "leaderboard": m.readout_leaderboard_}
    n_cols = m.preprocessor_.n_features_in_
    for k, X in (("clean", d["X"][2]), ("nan40", apply_mask(d["X"][2], mcar_mask(len(d["X"][2]), n_cols, 100)))):
        if reg:
            out[k] = {"rmse": float(root_mean_squared_error(d["y"][2], m.predict(X)))}
        else:
            p = m.predict_proba(X)
            out[k] = {"acc": float(accuracy_score(d["y"][2], m.classes_[np.argmax(p, 1)])),
                      "logloss": float(log_loss(d["y"][2], p, labels=m.classes_))}
    (RES / "library").mkdir(exist_ok=True)
    (RES / "library" / f"{ds}_s{seed}_{out['init']}_{readout}.json").write_text(json.dumps(out, indent=1))
    print("OK", out, flush=True)


if __name__ == "__main__":
    main()
