"""End-to-end showcase of TabJEPA Multimodal Tabular + Vision JEPA.

Runs immediately out-of-the-box using synthetic precomputed multi-layer `8x8` (`65`-token)
visual embeddings (zero vision dependencies required).

To run on raw image paths or PIL images inside a pandas DataFrame (requires `pip install "tabjepa[vision]"`):

    clf = TabJEPAMultimodalClassifier(
        image_col="xray_path",          # or "photo_path"
        vision_backbone="rad-dino",     # "dinov2" | "dinov3" | "rad-dino" | "siglip2"
        enable_ood=True,
    )
    clf.fit(df_train, y_train)
    probs = clf.predict_proba(df_test)
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from tabjepa import TabJEPAMultimodalClassifier


def make_synthetic_multimodal_dataset(
    n: int = 1200,
    d_tab: int = 10,
    n_vis_tokens: int = 65,  # 1 CLS + 8x8 fine spatial tokens
    vis_dim: int = 64,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 5)).astype(np.float32)

    X_tab = (z @ rng.normal(size=(5, d_tab)) + 0.20 * rng.normal(size=(n, d_tab))).astype(np.float32)
    base_v = (z @ rng.normal(size=(5, vis_dim))).astype(np.float32)
    vis = (
        base_v[:, None, :]
        + rng.normal(scale=0.12, size=(1, n_vis_tokens, vis_dim))
        + 0.18 * rng.normal(size=(n, n_vis_tokens, vis_dim))
    ).astype(np.float32)
    # Localized spatial visual cue (simulating e.g. enlarged cardiac silhouette or vehicle body damage)
    vis[:, 12, :5] += 1.4 * z

    score = 1.1 * z[:, 0] - 0.8 * z[:, 1] + 0.6 * z[:, 2] * z[:, 3] + 0.4 * z[:, 4]
    y = (score > np.median(score)).astype(np.int64)
    return X_tab, vis, y


def main() -> None:
    X, vis, y = make_synthetic_multimodal_dataset()

    # Semi-supervised split: 300 labeled + 600 unlabeled + 300 held-out test rows
    X_lab, vis_lab, y_lab = X[:300], vis[:300], y[:300]
    X_unlab, vis_unlab = X[300:900], vis[300:900]
    X_test, vis_test, y_test = X[900:], vis[900:], y[900:]

    model = TabJEPAMultimodalClassifier(
        vision_backbone="dinov3",
        d_model=64,
        n_layers=3,
        n_heads=4,
        epochs=20,
        enable_ood=True,
        ood_epochs=18,
        random_state=42,
    )
    model.fit(
        X_lab,
        y_lab,
        images=vis_lab,
        X_unlabeled=X_unlab,
        images_unlabeled=vis_unlab,
    )
    print(model.explain_config())

    # 1) Clean multimodal accuracy & representation health
    acc_clean = accuracy_score(y_test, model.predict(X_test, images=vis_test)) * 100
    health = model.representation_health(X_test, images=vis_test)
    print(
        f"\n[1. Clean Test] Accuracy: {acc_clean:.2f}% | "
        f"RankMe (tab={health['tabular']['gated_rankme']:.1f}, "
        f"fuse={health['fusion']['gated_rankme']:.1f}, "
        f"vis={health['visual']['gated_rankme']:.1f})"
    )

    # 2) Missing images at inference (calibrated SALT Tab -> Vis latent imputation)
    acc_noimg = accuracy_score(y_test, model.predict(X_test, images=None)) * 100
    print(f"[2. 100% Missing Images (SALT Imputation)] Accuracy: {acc_noimg:.2f}%")

    # 3) Unexpected 40% tabular NaNs at inference (MNAR-guarded Vis -> Tab imputation)
    rng = np.random.default_rng(7)
    X_nan = X_test.copy()
    X_nan[rng.random(X_nan.shape) < 0.40] = np.nan
    acc_nan = accuracy_score(y_test, model.predict(X_nan, images=vis_test)) * 100
    print(f"[3. 40% Tabular NaNs (Vis -> Tab Imputation)] Accuracy: {acc_nan:.2f}%")

    # 4) Zero-label Cross-Modal OOD detection (mismatched table-image pairs, 0 labels!)
    vis_swapped = np.roll(vis_test, shift=1, axis=0)
    s_clean = model.ood_score(X_test, images=vis_test)
    s_swap = model.ood_score(X_test, images=vis_swapped)
    y_ood = np.concatenate([np.zeros(len(s_clean)), np.ones(len(s_swap))])
    auc_ood = roc_auc_score(y_ood, np.concatenate([s_clean, s_swap]))
    print(f"[4. Zero-Label Cross-Modal OOD (Swapped Records)] ROC-AUC: {auc_ood:.4f}")

    # 5) CARAT / SuMi Selective Zero-Label Visual TTA under camera/scanner shift
    vis_shift = (vis_test * 1.65 + 1.10).astype(np.float32)
    acc_shift_before = accuracy_score(y_test, model.predict(X_test, images=vis_shift)) * 100
    adapted = model.adapt(X_test, images=vis_shift, mode="selective", steps=20, inplace=False)
    acc_shift_after = accuracy_score(y_test, adapted.predict(X_test, images=vis_shift)) * 100
    print(
        f"[5. CARAT Selective Visual TTA] Accuracy under shift: "
        f"{acc_shift_before:.2f}% -> {acc_shift_after:.2f}% "
        f"(shift_mag={adapted.tta_stats_['shift_mag']:.2f}, w_v2t={adapted.tta_stats_['w_v2t']:.4f})"
    )

    # 6) Calibrated uncertainty & Split Conformal prediction sets (90% coverage guarantee)
    sets = model.predict_set(X_test, images=vis_test, alpha=0.10)
    cov = float(np.mean([yt in ps for yt, ps in zip(y_test, sets)])) * 100
    avg_sz = float(np.mean([len(ps) for ps in sets]))
    print(f"[6. Conformal 90% Sets] T={model.temperature_:.3f} | Coverage: {cov:.1f}% (avg size={avg_sz:.2f})")


if __name__ == "__main__":
    main()
