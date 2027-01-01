"""Showcase of TabJEPA's 6 native tabular self-supervised superpowers beyond XGBoost."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from tabjepa import TabJEPAClassifier


def main() -> None:
    rng = np.random.default_rng(42)
    n, d = 3000, 16
    factors = rng.normal(size=(n, 5)).astype(np.float32)
    W = rng.normal(size=(5, d)).astype(np.float32)
    X = factors @ W + 0.15 * rng.normal(size=(n, d)).astype(np.float32)
    y = ((factors[:, 0] * factors[:, 1] + 0.5 * factors[:, 2]) > 0.0).astype(np.int64)

    # 1) Semi-supervised learning: only 300 labeled rows + 2,100 unlabeled rows
    X_lab, y_lab = X[:300], y[:300]
    X_unlab = X[300:2400]
    X_test, y_test = X[2400:], y[2400:]

    model = TabJEPAClassifier(
        preset="fast",
        readout="joint_jepa",
        missing_strategy="latent",
        random_state=42,
    )
    model.fit(X_lab, y_lab, X_unlabeled=X_unlab)
    print(model.explain_config())
    health = model.representation_health(X_test)
    print(
        f"\n[Clean Test] Accuracy: {accuracy_score(y_test, model.predict(X_test)) * 100:.2f}% | "
        f"dead_dims={health['dead_dims_pct'] * 100:.1f}%, gated_rankme={health['gated_rankme']:.1f}"
    )

    # 2) Unexpected 40% missing features at inference (zero retraining!)
    X_miss = X_test.copy()
    X_miss[rng.random(X_miss.shape) < 0.40] = np.nan
    print(
        f"[40% Missing NaNs, Latent Imputation] Accuracy: "
        f"{accuracy_score(y_test, model.predict(X_miss)) * 100:.2f}%"
    )

    # 3) Zero-label OOD / corruption detection (JEPA-Loc)
    X_corrupt = X_test.copy()
    X_corrupt[:, :6] += 2.5
    s_clean = model.ood_score(X_test)
    s_corrupt = model.ood_score(X_corrupt)
    y_ood = np.concatenate([np.zeros(len(s_clean)), np.ones(len(s_corrupt))])
    print(
        f"[Zero-Label OOD Detection] ROC-AUC: "
        f"{roc_auc_score(y_ood, np.concatenate([s_clean, s_corrupt])):.4f}"
    )

    # 4) Calibrated uncertainty & Split Conformal prediction sets (90% coverage guarantee)
    unc = model.predict_uncertainty(X_test)
    pred_sets = model.predict_set(X_test, alpha=0.10)
    cov = float(np.mean([yt in ps for yt, ps in zip(y_test, pred_sets)]))
    avg_sz = float(np.mean([len(ps) for ps in pred_sets]))
    print(
        f"[Calibrated Uncertainty & Conformal 90%] T={model.temperature_:.3f} | "
        f"mean_std={unc.mean():.4f} | coverage={cov * 100:.1f}% (avg set size={avg_sz:.2f})"
    )

    # 5) Unsupervised JEPA Test-Time Adaptation under calibration drift (0 shifted labels!)
    X_shift = X_test.copy()
    X_shift[:, :8] = X_shift[:, :8] * 1.45 + 0.75
    acc_before = accuracy_score(y_test, model.predict(X_shift)) * 100
    adapted = model.adapt(X_shift, steps=40, lr=5e-4, inplace=False)
    acc_after = accuracy_score(y_test, adapted.predict(X_shift)) * 100
    print(f"[Zero-Label JEPA TTA (Calibration Drift)] Accuracy: {acc_before:.2f}% -> {acc_after:.2f}%")

    # 6) Self-sparsifying S²-JEPA embeddings & exact nearest-neighbor search
    model.fit_sparse_index(X[:2400], target_sparsity=0.90)
    S_csr = model.encode(X_test, sparse=True, as_csr=True)
    sparsity = 1.0 - S_csr.nnz / (S_csr.shape[0] * S_csr.shape[1])
    indices, similarities = model.search(X_test[:5], k=5)
    print(f"[S²-JEPA Sparse Index] Sparsity: {sparsity * 100:.1f}% zeros | Top-5 sims row 0: {similarities[0].round(3)}")


if __name__ == "__main__":
    main()
