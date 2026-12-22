"""Calibration error and split-conformal coverage when 40% of the cells vanish at inference.

Everything is fitted on *clean* validation data (temperature and 90% conformal threshold), as a user
who does not expect missing values would do. Target coverage: 90%.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from common import RES
from data import load
from report_tables import DS, NEW, calibrated, table

from tabjepa.preprocess import TabularPreprocessor


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, hit = p.max(1), p.argmax(1) == y
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(hit[b == i].mean() - conf[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def main() -> None:
    body = []
    for ds in DS:
        d = load(ds)
        reg = d["task"] == "regression"
        pre = TabularPreprocessor(cat_features=d["cat"]).fit(d["X"][0].iloc[:200] if hasattr(d["X"][0], "iloc") else d["X"][0][:200])
        pre.fit_target(d["y"][0], d["task"])
        yv, yt = (pre.transform_target(d["y"][i]) if reg else pre.transform_target(d["y"][i]).astype(np.int64) for i in (1, 2))
        G = np.load(RES / "gbdt" / f"{ds}_preds.npz")
        out: dict[str, list] = defaultdict(list)
        for s in range(3):
            P = {t: calibrated(G, yv, reg, f"{t}_", str(s)) for t in ("tuned", "tuned_nanaug")}
            f, o = RES / "lab" / f"{ds}_s{s}_{NEW}_preds.npz", RES / "v02" / f"{ds}_s{s}_preds.npz"
            if f.exists():
                P["new"] = calibrated(np.load(f), yv, reg)
            if o.exists():
                P["v02"] = dict(np.load(o))
            for name, p in P.items():
                sc = (lambda q, y: np.abs(q - y)) if reg else (lambda q, y: 1 - q[np.arange(len(y)), y])
                thr = np.quantile(sc(p["va"], yv), min(1.0, np.ceil(0.9 * (len(yv) + 1)) / len(yv)))
                out[f"cov_{name}"].append(100 * float((sc(p["nan"], yt) <= thr).mean()))
                if not reg:
                    out[f"ece_{name}"].append(100 * ece(p["nan"], yt))
        m = lambda k: f"{np.mean(out[k]):.1f}" if out[k] else "—"  # noqa: E731
        names = ("tuned", "tuned_nanaug", "v02", "new")
        body.append([ds, *(m(f"ece_{n}") for n in names), *(m(f"cov_{n}") for n in names)])
    h = ["XGB", "XGB+NaN", "v0.2", "receta"]
    print(table(["Dataset", *(f"ECE {x} (%)" for x in h), *(f"Cobertura {x} (%)" for x in h)], body))


if __name__ == "__main__":
    main()
