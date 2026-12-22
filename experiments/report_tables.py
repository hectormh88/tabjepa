"""Builds every table of INFORME.md from the saved results, with paired bootstrap intervals on test."""

from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np
from common import RES, score
from data import load

from tabjepa.preprocess import TabularPreprocessor

DS = ["adult", "bank-marketing", "credit-default", "california", "diamonds", "higgs", "jannis", "helena"]
NEW, JEPA = "scratch+aug+ema", "jepa+aug+ema+lr0.0004"  # full profile without / with pretraining
GENTLE, GENTLE0 = "jepa+aug+ema+noskip+lr5e-05+hlr0.008+bs256", "scratch+aug+ema+noskip+hlr0.008+bs256"
P = "{:.4f}".format


def rows(kind: str, pat: str) -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted((RES / kind).glob(pat))]


def metric(r: dict) -> float:
    return r.get("logloss", r.get("rmse"))


def cell(rs: list[dict], k: str) -> str:
    if not rs:
        return "—"
    v = np.array([metric(r[k]) for r in rs])
    f = (lambda x: f"{x:.1f}") if v.mean() > 10 else P
    acc = f" ({100 * np.mean([r[k]['acc'] for r in rs]):.2f}%)" if "acc" in rs[0][k] else ""
    return f"{f(v.mean())}{acc} [{len(v)}]"


def losses(p: np.ndarray, y: np.ndarray, reg: bool) -> np.ndarray:
    if reg:
        return (p - y) ** 2
    p = np.clip(p.astype(np.float64), 1e-7, 1)
    return -np.log((p / p.sum(1, keepdims=True))[np.arange(len(y)), y])


def boot(a: np.ndarray, b: np.ndarray) -> str:
    """Relative change of the mean loss of `a` vs `b`, 95% paired bootstrap (negative favours `a`)."""
    r = np.random.default_rng(0)
    idx = [r.integers(0, len(a), len(a)) for _ in range(1000)]
    m = np.array([a[i].mean() / b[i].mean() - 1 for i in idx]) * 100
    lo, hi = np.quantile(m, [0.025, 0.975])
    mark = "**" if hi < 0 else "_" if lo > 0 else ""
    return f"{mark}{100 * (a.mean() / b.mean() - 1):+.1f}% [{lo:+.1f}, {hi:+.1f}]{mark}"


def table(head: list[str], body: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in (head, ["---"] * len(head), *body)) + "\n"


def calibrated(z, y: np.ndarray, reg: bool, prefix: str = "", suffix: str = "") -> dict[str, np.ndarray]:
    """Predictions after temperature scaling fitted on clean validation; the same rule for every model."""
    out = {k: z[f"{prefix}{k}{suffix}"] for k in ("va", "va_nan", "te", "nan")}
    if reg:
        return out

    def temper(p: np.ndarray, t: float) -> np.ndarray:
        q = np.log(np.clip(p.astype(np.float64), 1e-7, 1)) / t
        q = np.exp(q - q.max(1, keepdims=True))
        return q / q.sum(1, keepdims=True)

    t = min(np.linspace(0.7, 1.6, 31), key=lambda t: losses(temper(out["va"], t), y, False).mean())
    return {k: temper(v, t) for k, v in out.items()}


def main() -> None:
    t1, t2, t3, t4, t5 = [], [], [], [], []
    extra = sys.argv[1:]  # further lab variants to tabulate
    more = []
    for ds in DS:
        d = load(ds)
        pre = TabularPreprocessor(cat_features=d["cat"]).fit(d["X"][0][:200] if not hasattr(d["X"][0], "iloc") else d["X"][0].iloc[:200])
        pre.fit_target(d["y"][0], d["task"])
        reg = d["task"] == "regression"
        yv, yt = (pre.transform_target(d["y"][i]) if reg else pre.transform_target(d["y"][i]).astype(np.int64) for i in (1, 2))
        G = np.load(RES / "gbdt" / f"{ds}_preds.npz")
        M: dict[str, dict[int, dict]] = defaultdict(dict)
        val: dict[tuple[str, int], float] = {}
        chosen: list[str] = []
        for s in range(3):
            if "tuned_nanaug_va_nan0" in G:
                for tag in ("default", "tuned", "tuned_nanaug"):
                    M[tag][s] = calibrated(G, yv, reg, f"{tag}_", str(s))
            for v in (NEW, JEPA, GENTLE, GENTLE0, *extra):
                f = RES / "lab" / f"{ds}_s{s}_{v}_preds.npz"
                if f.exists():
                    M[v][s] = calibrated(np.load(f), yv, reg)
                    val[v, s] = json.loads((RES / "lab" / f"{ds}_s{s}_{v}.json").read_text())["val_loss"]
            both = [v for v in (JEPA, GENTLE) if (v, s) in val]
            if len(both) == 2:  # what readout="masked_auto" does: train both, keep the best on validation
                pick = min(both, key=lambda v: val[v, s])
                M["auto"][s] = M[pick][s]
                chosen.append("suave" if pick == GENTLE else "completo")
            f = RES / "v02" / f"{ds}_s{s}_preds.npz"
            if f.exists():
                M["v02"][s] = dict(np.load(f))  # v0.2 already calibrates its probabilities
        for s, n in M["auto"].items():
            if s in M["tuned"]:
                M["blend"][s] = {}
                for va, te, tag in (("va", "te", "tuned"), ("va_nan", "nan", "tuned_nanaug")):
                    x = M[tag][s]
                    w = min(np.linspace(0, 1, 21), key=lambda w: losses(w * n[va] + (1 - w) * x[va], yv, reg).mean())
                    M["blend"][s][te] = w * n[te] + (1 - w) * x[te]

        def res(name: str, k: str) -> str:
            return cell([{k: score(p[k], yt, reg, pre.y_std_)} for p in M[name].values() if k in p], k)

        def cmp(a: str, b: str, k: str) -> str:
            ss = [s for s in M[a] if s in M[b] and k in M[a][s] and k in M[b][s]]
            if not ss:
                return "—"
            la, lb = (np.mean([losses(M[m][s][k], yt, reg) for s in ss], axis=0) for m in (a, b))
            return f"{boot(la, lb)} ({len(ss)})"

        cols = ("default", "tuned", "tuned_nanaug", "v02", NEW, "auto", "blend")
        for t, k in ((t1, "te"), (t2, "nan")):
            t.append([ds, *(res(c, k) for c in cols)])
        t3.append([ds, cmp("auto", "tuned", "te"), cmp("blend", "tuned", "te"), cmp("auto", "tuned_nanaug", "nan"), cmp("blend", "tuned_nanaug", "nan"), "/".join(chosen)])
        t4.append([ds, cmp("auto", "v02", "te"), cmp("auto", "v02", "nan"), cmp(NEW, "v02", "te"), cmp(NEW, "v02", "nan")])
        t5.append([ds, cmp(JEPA, NEW, "te"), cmp(JEPA, NEW, "nan"), cmp(GENTLE, GENTLE0, "te"), cmp(GENTLE, GENTLE0, "nan"), cmp("auto", NEW, "te"), cmp("auto", NEW, "nan")])
        more += [[ds, v, res(v, "te"), res(v, "nan"), cmp(v, "v02", "te"), cmp(v, "tuned_nanaug", "nan")] for v in extra if M[v]]
    head = ["Dataset", "XGB README", "XGB ajustado", "XGB ajustado + NaN", "tabjepa v0.2", "Receta, sin JEPA", "Receta, JEPA + auto", "Mezcla auto + XGB"]
    print("## clean\n" + table(head, t1) + "\n## nan40\n" + table(head, t2))
    print("## vs xgb (loss change)\n" + table(["Dataset", "Red vs XGB, completo", "Mezcla vs XGB, completo",
                                                 "Red vs XGB+NaN, 40% faltante", "Mezcla vs XGB+NaN, 40% faltante", "Perfil elegido"], t3))
    print("## vs v0.2\n" + table(["Dataset", "JEPA + auto, completo", "JEPA + auto, 40% faltante", "Sin JEPA, completo", "Sin JEPA, 40% faltante"], t4))
    print("## jepa vs scratch\n" + table(["Dataset", "Perfil completo, completo", "Perfil completo, 40%", "Perfil suave, completo", "Perfil suave, 40%",
                                          "auto vs sin JEPA, completo", "auto vs sin JEPA, 40%"], t5))
    if more:
        print("## extra variants\n" + table(["Dataset", "Variante", "Completo", "40% faltante", "vs v0.2, completo", "vs XGB+NaN, 40%"], more))
    few, meth = defaultdict(list), ["xgb_default", "xgb_tuned", "jepa_frozen", "scratch_masked", "jepa_masked"]
    for r in rows("fewlabel", "*.json"):
        few[r["dataset"], r["n_labels"]].append(r)
    body, wins, ratio = [], defaultdict(int), defaultdict(list)
    for (ds, n), rs in sorted(few.items(), key=lambda k: (k[0][1], DS.index(k[0][0]))):
        body.append([ds, str(n), *(f"{np.mean([metric(r[m]) for r in rs]):.4g}" for m in meth), str(len(rs))])
        for r in rs:
            for a, b in (("jepa_masked", "scratch_masked"), ("jepa_masked", "xgb_tuned"), ("jepa_frozen", "xgb_tuned"), ("scratch_masked", "xgb_tuned")):
                wins[n, a, b] += metric(r[a]) < metric(r[b])
                ratio[n, a, b].append(np.log(metric(r[a]) / metric(r[b])))
    print("## few labels\n" + table(["Dataset", "Etiquetas", *meth, "n"], body))
    for k, v in sorted(ratio.items()):
        print(f"{k}: wins {wins[k]}/{len(v)}, geometric mean change {100 * (np.exp(np.mean(v)) - 1):+.1f}%")
    print("\n## muon")
    for ds in DS:
        for r in rows("lab", f"{ds}_s?_{NEW}+muon*.json"):
            b = json.loads((RES / "lab" / f"{ds}_s{r['seed']}_{NEW}.json").read_text())
            print(ds, r["seed"], r["variant"].split("ema+")[1], f"val {b['val_loss']:.5f}->{r['val_loss']:.5f}",
                  *(f"{k} {metric(b[k]):.4f}->{metric(r[k]):.4f}" for k in ("clean", "nan40")), f"ep {b['epochs']}->{r['epochs']} sec {b['fit_sec']:.0f}->{r['fit_sec']:.0f}")
    print("\n## pretraining variants\n" + table(["Dataset", "Variante", "Sonda val", "Sonda test", "OOD ColSwap", "Rango efectivo"], [
        [r["dataset"], r["variant"], P(r["probe_val"]), P(r["probe_test"]), f"{r['ood_colswap']:.3f}", f"{r['per_col_erank']:.1f}"]
        for r in rows("pretrain", "*.json")]))


if __name__ == "__main__":
    main()
