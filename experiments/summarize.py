"""Print one table per experiment family from results/ (mean over seeds, number of seeds in brackets)."""

from __future__ import annotations

import json
from collections import defaultdict

from common import RES


def rows(kind: str) -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted((RES / kind).glob("*.json"))]


def main() -> None:
    T: dict[str, dict[str, list[tuple[dict, dict]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows("gbdt"):
        for tag in ("default", "tuned", "tuned_nanaug"):
            T[r["dataset"]][f"xgb {tag}"] = [(x["clean"], x["nan40"]) for x in r[tag]]
    for r in rows("v02"):
        T[r["dataset"]]["tabjepa v0.2"].append((r["clean"], r["nan40"]))
    for r in rows("lab"):
        T[r["dataset"]][f"lab {r['variant']}"].append((r["clean"], r["nan40"]))
    for ds, models in T.items():
        print(f"\n{ds}")
        for name, v in models.items():
            cells = []
            for part in (0, 1):
                for k in v[0][part]:
                    x = [e[part][k] for e in v]
                    mean = sum(x) / len(x)
                    sd = (sum((a - mean) ** 2 for a in x) / max(1, len(x) - 1)) ** 0.5
                    cells.append(f"{'nan40 ' if part else ''}{k}={mean:.4f}±{sd:.4f}")
            print(f"  {name:28s} [{len(v)}] " + "  ".join(cells))
    P = rows("pretrain")
    if P:
        print("\npretraining variants (linear probe, zero-label OOD)")
        for r in P:
            print(f"  {r['dataset']:15s} s{r['seed']} {r['variant']:8s} probe_val={r['probe_val']:.4f} "
                  f"probe_test={r['probe_test']:.4f} row_var={r['row_var_share']:.3f} "
                  f"col_erank={r['per_col_erank']:.1f} ood_swap={r['ood_colswap']:.3f} {r['pretrain_sec']:.0f}s")


if __name__ == "__main__":
    main()
