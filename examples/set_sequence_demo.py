"""End-to-end 3D Set & Sequence Tabular JEPA demo (zero extra dependencies beyond core tabjepa).

Demonstrates industrial 1-to-many batch blending (`N` batches x variable `L_i` lots x `D_c`
lot sensors + `D_g` global batch parameters):
  1. Unordered Set (`ordered=False`): exact permutation invariance + extrapolation to unseen larger L_i
  2. Adaptive Split Conformal prediction intervals & TabM epistemic uncertainty
  3. Resilience under 30% missing lot sensors (zero-shot 1-step contextual JEPA+Aux imputation)
  4. Universal Zero-Label Hybrid OOD detection + per-lot faulty-lot localization
  5. Ordered Sequence (`ordered=True`): sequential charging process where lot order matters
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from tabjepa import TabJEPASetRegressor


def simulate_industrial_blends(
    n: int,
    l_min: int,
    l_max: int,
    *,
    ordered: bool = False,
    inject_ood_rate: float = 0.0,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    X_global = np.column_stack(
        [
            rng.normal(25.0, 6.0, size=n),   # ambient_temp
            rng.normal(320.0, 60.0, size=n), # mixer_rpm
            rng.normal(30.0, 8.0, size=n),   # mix_time
        ]
    ).astype(np.float32)

    X_child, weights, ood_lots = [], [], []
    y = np.zeros(n, dtype=np.float32)
    ood_batch = np.zeros(n, dtype=np.int64)

    for i in range(n):
        L = int(rng.integers(l_min, l_max + 1))
        temp = np.clip(rng.normal(55.0, 18.0, size=L), 15.0, 105.0)
        ph = np.clip(rng.normal(5.2, 1.4, size=L), 1.5, 9.5)
        acid = np.clip(2.8 - 0.35 * (ph - 5.0) + rng.normal(0.0, 0.5, size=L), 0.1, 6.0)
        solids = np.clip(rng.normal(38.0, 8.0, size=L), 15.0, 65.0)
        w = rng.dirichlet(np.ones(L) * 1.8).astype(np.float32)
        lot_ood = np.zeros(L, dtype=np.int64)

        if inject_ood_rate > 0.0 and rng.random() < inject_ood_rate:
            ood_batch[i] = 1
            bad = int(rng.integers(0, L))
            lot_ood[bad] = 1
            # Physically impossible sensor/dosing violation inside one lot
            ph[bad] = rng.uniform(8.5, 9.5)
            acid[bad] = rng.uniform(5.0, 6.0)
            temp[bad] = rng.uniform(98.0, 108.0)

        t_n = (temp - 55.0) / 20.0
        ph_n = (5.0 - ph) / 1.5
        ac_n = (acid - 2.5) / 1.0
        sol_n = (solids - 38.0) / 10.0

        if not ordered:
            # Unordered intra-lot hot*acid coupling (blind to separate column averages!)
            hot_acid = np.maximum(0.0, t_n + 0.3) * np.maximum(0.0, ph_n + 0.2) * np.maximum(0.0, ac_n + 0.4)
            y[i] = float(
                50.0
                + 5.0 * np.sum(w * sol_n)
                + 12.0 * np.sum(w * hot_acid)
                + 1.5 * (X_global[i, 0] - 25.0) / 6.0
                + rng.normal(0.0, 0.8)
            )
        else:
            # Ordered sequential reactor: early acid + subsequent hot solids drives viscosity
            cat, gel = 0.0, 0.0
            for t in range(L):
                gel = 0.85 * gel + 4.0 * max(0.0, cat) * max(0.0, t_n[t] + 0.4) * max(0.0, sol_n[t] + 0.5)
                cat = max(0.0, 0.75 * cat + max(0.0, ac_n[t] + 0.2) * max(0.0, ph_n[t] + 0.3))
            y[i] = float(48.0 + 4.0 * np.sum(w * sol_n) + gel + rng.normal(0.0, 0.8))

        X_child.append(np.stack([temp, ph, acid, solids, w], axis=1).astype(np.float32))
        weights.append(w)
        ood_lots.append(lot_ood)

    return X_global, X_child, weights, y, ood_batch, ood_lots


def main() -> None:
    print("=== 1. Unordered 3D Industrial Batch Blending (ordered=False) ===")
    Xg_tr, Xc_tr, w_tr, y_tr, _, _ = simulate_industrial_blends(600, 2, 6, ordered=False, seed=42)
    Xg_te, Xc_te, w_te, y_te, _, _ = simulate_industrial_blends(150, 2, 6, ordered=False, seed=43)
    Xg_ex, Xc_ex, w_ex, y_ex, _, _ = simulate_industrial_blends(120, 8, 12, ordered=False, seed=44)
    Xg_ood, Xc_ood, w_ood, _, ood_b, ood_l = simulate_industrial_blends(
        150, 3, 6, ordered=False, inject_ood_rate=0.5, seed=45
    )

    model = TabJEPASetRegressor(
        ordered=False,
        d_model=64,
        n_layers=2,
        n_heads=4,
        tabm_k=8,
        hidden_dim=128,
        epochs=40,
        enable_ood=True,
        ood_epochs=20,
        random_state=42,
    )
    model.fit(Xc_tr, y_tr, X_global=Xg_tr, child_weights=w_tr)
    print(model.explain_config())

    y_hat, lo90, hi90 = model.predict_interval(Xc_te, X_global=Xg_te, child_weights=w_te, alpha=0.10)
    rmse_id = float(np.sqrt(np.mean((y_te - y_hat) ** 2)))
    cov90 = float(np.mean((y_te >= lo90) & (y_te <= hi90)))

    # Permutation invariance verification
    rng = np.random.default_rng(7)
    Xc_perm, w_perm = [], []
    for c_i, w_i in zip(Xc_te, w_te):
        p = rng.permutation(len(c_i))
        Xc_perm.append(c_i[p])
        w_perm.append(w_i[p])
    perm_diff = float(np.max(np.abs(y_hat - model.predict(Xc_perm, X_global=Xg_te, child_weights=w_perm))))

    # Unseen larger mixture-size extrapolation (train L=2..6 -> test L=8..12)
    y_ex_hat = model.predict(Xc_ex, X_global=Xg_ex, child_weights=w_ex)
    rmse_ex = float(np.sqrt(np.mean((y_ex - y_ex_hat) ** 2)))

    # 30% missing lot sensors (zero-shot contextual JEPA+Aux imputation)
    Xc_nan = []
    for c_i in Xc_te:
        cn = c_i.copy()
        m = rng.random((len(cn), 4)) < 0.30
        cn[:, :4][m] = np.nan
        Xc_nan.append(cn)
    rmse_nan30 = float(np.sqrt(np.mean((y_te - model.predict(Xc_nan, X_global=Xg_te, child_weights=w_te)) ** 2)))

    # Zero-label Hybrid OOD + per-lot faulty-lot localization
    b_scores, l_scores = model.ood_score(Xc_ood, X_global=Xg_ood, child_weights=w_ood, return_lot_scores=True)
    b_auroc = float(roc_auc_score(ood_b, b_scores))
    top1_hits = [
        int(ood_l[i][int(np.argmax(l_scores[i, : len(ood_l[i])]))] == 1)
        for i in np.where(ood_b == 1)[0]
    ]
    health = model.representation_health(Xc_te, X_global=Xg_te, child_weights=w_te)

    print(f"  ID Test RMSE (L=2..6):      {rmse_id:.3f} | Conformal 90% cov: {cov90:.1%}")
    print(f"  Extrap RMSE (L=8..12):      {rmse_ex:.3f} | Perm max |diff|:   {perm_diff:.6f}")
    print(f"  30% NaN Lot Sensors RMSE:   {rmse_nan30:.3f}")
    print(f"  Zero-Label Hybrid OOD:      Batch AUROC={b_auroc:.3f} | Faulty-Lot Top-1={np.mean(top1_hits):.1%}")
    print(f"  Representation Health:      dead_dims={health['dead_dims_pct']:.1f}% | gated_rankme={health['gated_rankme']:.1f}")

    print("\n=== 2. Ordered Sequential Reactor (ordered=True) ===")
    Xg_s_tr, Xc_s_tr, w_s_tr, y_s_tr, _, _ = simulate_industrial_blends(600, 3, 7, ordered=True, seed=99)
    Xg_s_te, Xc_s_te, w_s_te, y_s_te, _, _ = simulate_industrial_blends(150, 3, 7, ordered=True, seed=100)
    seq_model = TabJEPASetRegressor(
        ordered=True, d_model=64, n_layers=2, n_heads=4, tabm_k=8, hidden_dim=128, epochs=40, random_state=99
    )
    seq_model.fit(Xc_s_tr, y_s_tr, X_global=Xg_s_tr, child_weights=w_s_tr)
    p_seq = seq_model.predict(Xc_s_te, X_global=Xg_s_te, child_weights=w_s_te)
    p_rev = seq_model.predict([c[::-1].copy() for c in Xc_s_te], X_global=Xg_s_te, child_weights=[w[::-1].copy() for w in w_s_te])
    print(f"  Seq Test RMSE:              {float(np.sqrt(np.mean((y_s_te - p_seq) ** 2))):.3f}")
    print(f"  Mean |pred(orig) - pred(reversed)|: {float(np.mean(np.abs(p_seq - p_rev))):.3f} (order-sensitive!)")


if __name__ == "__main__":
    main()
