"""Tables for the fresh-partition comparison (partitions.py).

Rule fixed before looking at the results: for each dataset, the relative change of the mean test loss is
computed per partition; the 95% interval uses the Nadeau-Bengio corrected t-test, which accounts for the
training sets of different partitions overlapping. "Wins" means the whole interval is below zero.

`blend` pairs `masked_auto` with a tuned XGBoost per scenario (30 random configurations each). `lib` is what
`readout="masked_blend"` does: one untuned XGBoost and one weight, both from `blend_budget.py`.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
from common import RES, score
from data import load
from report_tables import DS, calibrated, losses, table
from scipy.stats import t as student

from tabjepa.preprocess import TabularPreprocessor

DIR, PARTS = RES / "partitions", (1, 2, 3, 4, 5)
PAIRS = [("auto_net", "tuned", "te"), ("blend", "tuned", "te"), ("auto_net", "tuned_nanaug", "nan"), ("blend", "tuned_nanaug", "nan"),
         ("auto_net", "v02", "te"), ("auto_net", "v02", "nan"), ("v02", "tuned", "te"), ("v02", "tuned_nanaug", "nan")]
LIB = [("lib", "tuned", "te"), ("lib", "tuned_nanaug", "nan"), ("lib", "v02", "te"), ("lib", "v02", "nan"),
       ("lib", "auto_net", "te"), ("lib", "auto_net", "nan")]


def interval(r: list[float], ratio: float) -> tuple[float, float, float]:
    """Mean and corrected 95% interval of per-partition relative changes (in %); `ratio` = n_test / n_train."""
    x, n = 100 * np.array(r), len(r)
    if n < 2:
        return float(x.mean()), float("nan"), float("nan")
    h = student.ppf(0.975, n - 1) * x.std(ddof=1) * np.sqrt(1 / n + ratio)
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def main() -> None:
    rel: dict[tuple, list[float]] = defaultdict(list)
    met: dict[tuple, list[dict]] = defaultdict(list)
    prof: dict[str, list[str]] = defaultdict(list)
    weights: dict[str, list[float]] = defaultdict(list)
    ratio = {}
    for ds in DS:
        for p in PARTS:
            f = {k: DIR / f"{ds}_p{p}_{k}_preds.npz" for k in ("xgb", "net_masked_auto", "net_auto")}
            if not all(x.exists() for x in f.values()):
                continue
            d = load(ds, p)
            reg = d["task"] == "regression"
            ratio[ds] = len(d["y"][2]) / len(d["y"][0])
            pre = TabularPreprocessor(cat_features=d["cat"]).fit(d["X"][0].iloc[:200] if hasattr(d["X"][0], "iloc") else d["X"][0][:200])
            pre.fit_target(d["y"][0], d["task"])
            yv, yt = (pre.transform_target(d["y"][i]) if reg else pre.transform_target(d["y"][i]).astype(np.int64) for i in (1, 2))
            G = np.load(f["xgb"])
            M = {k: calibrated(G, yv, reg, f"{k}_") for k in ("tuned", "tuned_nanaug")}
            M["auto_net"], M["v02"] = dict(np.load(f["net_masked_auto"])), dict(np.load(f["net_auto"]))
            M["blend"] = {}
            for va, te, tag in (("va", "te", "tuned"), ("va_nan", "nan", "tuned_nanaug")):
                a, x = M["auto_net"], M[tag]
                w = min(np.linspace(0, 1, 21), key=lambda w: losses(w * a[va] + (1 - w) * x[va], yv, reg).mean())
                M["blend"][te] = w * a[te] + (1 - w) * x[te]
            B, a = np.load(RES / "blend_budget" / f"{ds}_p{p}_preds.npz"), M["auto_net"]
            grid = np.linspace(0, 1, 21)
            clean, hidden = (np.array([losses(w * a[k] + (1 - w) * B[f"t1_{k}"], yv, reg).mean() for w in grid])
                             for k in ("va", "va_nan"))
            w = grid[np.argmin(clean / clean[-1] + hidden / hidden[-1])]
            M["lib"] = calibrated({k: w * a[k] + (1 - w) * B[f"t1_{k}"] for k in ("va", "va_nan", "te", "nan")}, yv, reg)
            weights[ds].append(float(w))
            for a, b, k in PAIRS + LIB:
                rel[ds, a, b, k].append(losses(M[a][k], yt, reg).mean() / losses(M[b][k], yt, reg).mean() - 1)
            for name, P in M.items():
                for k in ("te", "nan"):
                    met[ds, name, k].append(score(P[k], yt, reg, pre.y_std_))
            prof[ds].append(json.loads((DIR / f"{ds}_p{p}_net_masked_auto.json").read_text())["readout"].replace("masked_tabm", "").strip("_") or "full")

    def show(ds: str, name: str, k: str) -> str:
        v = met[ds, name, k]
        m = [r.get("logloss", r.get("rmse")) for r in v]
        acc = f" ({100 * np.mean([r['acc'] for r in v]):.2f}%)" if "acc" in v[0] else ""
        return (f"{np.mean(m):.1f}" if np.mean(m) > 10 else f"{np.mean(m):.4f}") + acc

    done = [ds for ds in DS if prof[ds]]
    head = ["Dataset", "XGB", "XGB + NaN", "v0.2", "masked_auto", "Mezcla", "masked_blend"]
    for title, k in (("clean", "te"), ("nan40", "nan")):
        print(f"## {title}\n" + table(head, [[ds, *(show(ds, m, k) for m in ("tuned", "tuned_nanaug", "v02", "auto_net", "blend", "lib"))] for ds in done]))
    tally: dict[tuple, list[int]] = defaultdict(lambda: [0, 0, 0])

    def changes(ds: str, pairs: list[tuple], extra: list) -> list[str]:
        row = [f"{ds} ({len(prof[ds])})"]
        for pair in pairs:
            r = rel[(ds, *pair)]
            m, lo, hi = interval(r, ratio[ds])
            i = 0 if hi < 0 else 2 if lo > 0 else 1
            tally[pair][i] += 1
            mark = ("**", "", "_")[i]
            row.append(f"{mark}{m:+.1f}% [{lo:+.1f}, {hi:+.1f}]{mark} {sum(x < 0 for x in r)}/{len(r)}")
        return [*row, "/".join(f"{x:.2f}" if isinstance(x, float) else x for x in extra)]

    for title, pairs, last, extra in (("changes", PAIRS, "Perfil", prof), ("masked_blend", LIB, "Peso de la red", weights)):
        body = [changes(ds, pairs, extra[ds]) for ds in done]
        print(f"## {title}\n" + table(["Dataset (particiones)", *(f"{a} vs {b}, {k}" for a, b, k in pairs), last], body))
    for pair, (win, tie, loss) in tally.items():
        print(f"{pair}: gana {win}, sin diferencia {tie}, pierde {loss}")


if __name__ == "__main__":
    main()
