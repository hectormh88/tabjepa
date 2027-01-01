"""Generate flagship TabJEPA vs. XGBoost benchmark figure for the `tabjepa` README.

Builds a clean 2x2 overview figure (`docs/figures/tabjepa_overview_vs_xgboost.png`) from:
  - Panel A: Live 9-dataset clean performance (`preset="auto"`, `readout="auto"`) vs. XGBoost & LightGBM
    (loaded directly from `benchmarks/results/bench_standard6.json` and `bench_unseen.json`).
  - Panel B: Complete & 40% missing-data relative loss reduction of `readout="masked_blend"` vs. a
    tuned XGBoost (trained on 10 masked copies for the 40% missing regime; 8 datasets x 5 partitions, 95% CI).
  - Panel C: Unsupervised Calibration-Drift Test-Time Adaptation (`adapt()`, 0 shifted labels) vs.
    unadapted XGBoost across 8 real-world datasets (16 runs).
  - Panel D: Zero-Label OOD detection (`JEPA-Loc` ColSwap AUROC vs. XGBoost confidence on tabular
    datasets from JSON + Cross-Modal SALT OOD vs. linear Ridge on 3 public MulTaBench datasets).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"
FIG_DIR = BENCH_DIR.parent / "docs" / "figures"

# Verified 8-dataset x 5-partition study: `masked_blend` vs. Tuned XGBoost
# Positive % = lower test log-loss (or MSE for regression) than tuned XGBoost (95% CI across 5 partitions).
# For 40% missing cells, the XGBoost rival was tuned AND trained on train + 10 masked 40%-NaN copies.
MASKED_BLEND_5PART = [
    # (label, clean_red, clean_lo, clean_hi, miss_red, miss_lo, miss_hi)
    ("California (Reg.)", 9.1, 5.4, 12.9, -0.4, -3.4, 2.6),
    ("Helena (100-cls)", 6.9, 6.5, 7.4, 8.4, 7.9, 9.0),
    ("Jannis (4-cls)", 6.4, 5.6, 7.2, 7.5, 7.1, 7.9),
    ("Diamonds* (Reg.)", 6.2, 4.0, 8.4, 2.1, 0.4, 3.9),
    ("Bank Mktg*", 4.3, 3.8, 4.8, 1.2, 0.2, 2.2),
    ("Higgs (28D)", 1.3, 0.7, 1.8, 0.5, 0.4, 0.7),
    ("Credit Def.*", 0.4, 0.0, 0.7, 0.8, 0.5, 1.2),
    ("Adult (14D)", 0.0, -0.8, 0.8, -0.1, -1.1, 1.0),
]

# Verified 16-run / 8-dataset Calibration-Drift TTA (`adapt()`, 0 shifted labels) vs. Unadapted XGBoost
# Positive % = lower test log-loss / RMSE than unadapted XGBoost under 50% feature scale/offset drift.
TTA_DRIFT_VS_XGB = [
    ("Superconductivity", 53.3),
    ("California (Reg.)", 49.3),
    ("Taiwanese Bankr.*", 17.0),
    ("Helena (100-cls)", 16.0),
    ("Jannis (54D)", 15.2),
    ("Higgs (28D)", 9.9),
    ("HELOC*", 4.5),
    ("Polish Bankr.", 1.4),
]

# Verified 3-seed Zero-Label Cross-Modal OOD AUROC (mismatched table-image records, 0 labels)
MULTIMODAL_OOD = [
    ("DVM-Car (MM)*", 0.9437, 0.8220),
    ("CheXpert (MM)", 0.8596, 0.8042),
    ("PetFinder (MM)", 0.7544, 0.6681),
]


def main() -> None:
    s6 = json.loads((RESULTS_DIR / "bench_standard6.json").read_text(encoding="utf-8"))["datasets"]
    un = json.loads((RESULTS_DIR / "bench_unseen.json").read_text(encoding="utf-8"))["datasets"]

    ordered = [
        ("Helena (100-cls)", s6["helena"], False),
        ("ALOI (1000-cls)", s6["aloi"], False),
        ("Jannis (54D)", s6["jannis"], False),
        ("Higgs (28D)", s6["higgs"], False),
        ("Adult (14D)", s6["adult"], False),
        ("California (Reg.)", s6["california"], False),
        ("Diamonds* (Reg.)", un["diamonds"], True),
        ("Bank Mktg*", un["bank-marketing"], True),
        ("Credit Def.*", un["credit-default"], True),
    ]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )

    fig, axs = plt.subplots(2, 2, figsize=(17.5, 11.4), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    ax1, ax2 = axs[0]
    ax3, ax4 = axs[1]

    # =========================================================================
    # Panel A: Clean Tabular Performance vs. XGBoost (`preset="auto"`, 9 datasets)
    # =========================================================================
    labels_a = [x[0] for x in ordered]
    y_a = np.arange(len(ordered), dtype=float)
    y_a = np.where(y_a >= 6, y_a + 0.50, y_a)

    tj_delta: list[float] = []
    lgb_delta: list[float] = []
    raw_annots: list[str] = []
    for _, d, _ in ordered:
        if d["task_type"] == "regression":
            xgb_r = d["xgboost"]["clean"]["rmse"]
            tj_r = d["tabjepa_pure"]["clean"]["rmse"]
            lgb_r = d["lightgbm"]["clean"]["rmse"]
            tj_delta.append((xgb_r - tj_r) / xgb_r * 100.0)
            lgb_delta.append((xgb_r - lgb_r) / xgb_r * 100.0)
            raw_annots.append(f"RMSE {tj_r:.1f}" if tj_r > 10 else f"RMSE {tj_r:.3f}")
        else:
            xgb_a = d["xgboost"]["clean"]["accuracy"] * 100.0
            tj_a = d["tabjepa_pure"]["clean"]["accuracy"] * 100.0
            lgb_a = d["lightgbm"]["clean"]["accuracy"] * 100.0
            tj_delta.append(tj_a - xgb_a)
            lgb_delta.append(lgb_a - xgb_a)
            raw_annots.append(f"{tj_a:.2f}%")

    CLIP_MIN = -6.5
    tj_plot = [max(CLIP_MIN, v) for v in tj_delta]
    lgb_plot = [max(CLIP_MIN, v) for v in lgb_delta]

    h_a = 0.34
    ax1.axvline(0.0, color="#334155", linestyle="--", linewidth=1.2, zorder=2)
    b_tj = ax1.barh(
        y_a - h_a / 2, tj_plot, height=h_a, color="#1D4ED8", label="TabJEPA (pure neural, auto)", zorder=3
    )
    ax1.barh(
        y_a + h_a / 2, lgb_plot, height=h_a, color="#F59E0B", alpha=0.88, label="LightGBM", zorder=3
    )
    ax1.axhline(5.75, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax1.text(
        -6.9, 5.88, "* Unseen OpenML datasets (zero manual tuning)",
        fontsize=8.0, color="#475569", style="italic", va="top",
    )

    for i, (bar, delta, lbl) in enumerate(zip(b_tj, tj_delta, raw_annots)):
        x_val = bar.get_width()
        sign = "+" if delta >= 0 else ""
        unit = "%" if ordered[i][1]["task_type"] == "regression" else " pp"
        txt = f"{sign}{delta:.2f}{unit} ({lbl})"
        ha = "left" if x_val >= 0 else "right"
        pad = 0.16 if x_val >= 0 else -0.16
        ax1.text(
            x_val + pad,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center",
            ha=ha,
            fontsize=8.0,
            fontweight="bold" if delta > 0 else "normal",
            color="#1E3A8A" if delta > 0 else "#334155",
        )
        if lgb_delta[i] < CLIP_MIN:
            ax1.text(
                CLIP_MIN + 0.18,
                y_a[i] + h_a / 2,
                f"LGBM {lgb_delta[i]:.1f} pp (clipped)",
                va="center",
                ha="left",
                fontsize=7.4,
                color="#78350F",
                fontweight="bold",
            )

    ax1.set_yticks(y_a)
    ax1.set_yticklabels(labels_a, fontsize=9.0)
    ax1.invert_yaxis()
    ax1.set_xlim(-7.2, 11.8)
    ax1.set_xlabel("Gain vs. XGBoost Baseline (+pp Accuracy or +% RMSE reduction)", fontsize=9.0)
    ax1.set_title(
        "A. Pure Neural TabJEPA (preset='auto') vs. XGBoost & LightGBM",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        pad=9,
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.2)

    # =========================================================================
    # Panel B: Complete & 40% Missing Data vs. Tuned XGBoost (8 Datasets x 5 Splits)
    # =========================================================================
    y_b = np.arange(len(MASKED_BLEND_5PART), dtype=float)
    lbl_b = [x[0] for x in MASKED_BLEND_5PART]
    cl_m = np.array([x[1] for x in MASKED_BLEND_5PART])
    cl_err = np.array([[x[1] - x[2], x[3] - x[1]] for x in MASKED_BLEND_5PART]).T
    ms_m = np.array([x[4] for x in MASKED_BLEND_5PART])
    ms_err = np.array([[x[4] - x[5], x[6] - x[4]] for x in MASKED_BLEND_5PART]).T

    h_b = 0.35
    ax2.axvline(0.0, color="#334155", linestyle="--", linewidth=1.2, zorder=2)
    ax2.barh(
        y_b - h_b / 2,
        cl_m,
        xerr=cl_err,
        height=h_b,
        color="#1D4ED8",
        capsize=2.5,
        error_kw={"elinewidth": 1.0, "ecolor": "#1E293B"},
        label="Complete data (wins 7/8, ties 1)",
        zorder=3,
    )
    ax2.barh(
        y_b + h_b / 2,
        ms_m,
        xerr=ms_err,
        height=h_b,
        color="#0D9488",
        capsize=2.5,
        error_kw={"elinewidth": 1.0, "ecolor": "#1E293B"},
        label="40% missing vs. XGB trained on 10 masked copies (wins 6/8, ties 2)",
        zorder=3,
    )
    for i in range(len(MASKED_BLEND_5PART)):
        c_hi = MASKED_BLEND_5PART[i][3]
        m_hi = MASKED_BLEND_5PART[i][6]
        ax2.text(
            max(0.0, c_hi) + 0.25,
            y_b[i] - h_b / 2,
            f"{cl_m[i]:+.1f}%",
            va="center",
            ha="left",
            fontsize=7.9,
            fontweight="bold" if MASKED_BLEND_5PART[i][2] > 0 else "normal",
            color="#1E3A8A" if MASKED_BLEND_5PART[i][2] > 0 else "#475569",
        )
        ax2.text(
            max(0.0, m_hi) + 0.25,
            y_b[i] + h_b / 2,
            f"{ms_m[i]:+.1f}%",
            va="center",
            ha="left",
            fontsize=7.9,
            fontweight="bold" if MASKED_BLEND_5PART[i][5] > 0 else "normal",
            color="#0F766E" if MASKED_BLEND_5PART[i][5] > 0 else "#475569",
        )

    ax2.set_yticks(y_b)
    ax2.set_yticklabels(lbl_b, fontsize=9.0)
    ax2.invert_yaxis()
    ax2.set_xlim(-4.8, 15.2)
    ax2.set_xlabel("Test Loss Reduction vs. Tuned XGBoost (%, 95% CI over 5 Partitions)", fontsize=9.0)
    ax2.set_title(
        "B. Complete & 40% Missing Data: TabJEPA (masked_blend) vs. Tuned XGBoost",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        pad=9,
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=7.9)

    # =========================================================================
    # Panel C: Unsupervised Calibration-Drift TTA (`adapt()`, 0 shifted labels)
    # =========================================================================
    y_c = np.arange(len(TTA_DRIFT_VS_XGB), dtype=float)
    lbl_c = [x[0] for x in TTA_DRIFT_VS_XGB]
    vals_c = [x[1] for x in TTA_DRIFT_VS_XGB]

    ax3.axvline(0.0, color="#334155", linestyle="--", linewidth=1.2, zorder=2)
    bars_c = ax3.barh(
        y_c, vals_c, height=0.58, color="#2563EB", edgecolor="#1E3A8A", linewidth=0.7, zorder=3
    )
    for bar, v in zip(bars_c, vals_c):
        ax3.text(
            v + 0.9,
            bar.get_y() + bar.get_height() / 2.0,
            f"-{v:.1f}% error vs. XGBoost",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color="#1E3A8A",
        )
    ax3.set_yticks(y_c)
    ax3.set_yticklabels(lbl_c, fontsize=9.0)
    ax3.invert_yaxis()
    ax3.set_xlim(0.0, 74.0)
    ax3.set_xlabel("Error Reduction vs. Unadapted XGBoost under 50% Calibration Drift (%)", fontsize=9.0)
    ax3.set_title(
        "C. Unsupervised Test-Time Adaptation (adapt(), 0 Shifted Labels — 8/8 Wins)",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        pad=9,
    )
    ax3.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.text(
        72.5,
        7.35,
        "* Unseen confirmation datasets (15/16 shifted runs won)",
        fontsize=8.0,
        color="#475569",
        style="italic",
        ha="right",
    )

    # =========================================================================
    # Panel D: Zero-Label OOD Detection (`JEPA-Loc` & Cross-Modal SALT OOD)
    # =========================================================================
    ood_rows: list[tuple[str, float, float, str]] = []
    for name_lbl, d, _ in ordered:
        if d["task_type"] != "regression":
            tj_auc = float(d["tabjepa_pure"]["ood_colswap_auc"])
            xgb_auc = float(d["xgboost"]["ood_colswap_auc"] or 0.5)
            ood_rows.append((name_lbl, tj_auc, xgb_auc, "tab"))
    for mm_lbl, tj_auc, r_auc in MULTIMODAL_OOD:
        ood_rows.append((mm_lbl, tj_auc, r_auc, "mm"))

    y_d = np.arange(len(ood_rows), dtype=float)
    n_tab_ood = sum(1 for r in ood_rows if r[3] == "tab")
    y_d = np.where(y_d >= n_tab_ood, y_d + 0.55, y_d)

    lbl_d = [r[0] for r in ood_rows]
    tj_ood = [r[1] for r in ood_rows]
    base_ood = [r[2] for r in ood_rows]

    h_d = 0.35
    ax4.axvline(0.50, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)
    ax4.barh(
        y_d - h_d / 2,
        tj_ood,
        height=h_d,
        color="#1D3557",
        label="TabJEPA OOD (0 labels: JEPA-Loc / Cross-Modal SALT)",
        zorder=3,
    )
    ax4.barh(
        y_d + h_d / 2,
        base_ood,
        height=h_d,
        color="#E76F51",
        alpha=0.88,
        label="Baseline (XGBoost confidence on tabular / Ridge on multimodal)",
        zorder=3,
    )
    ax4.axhline(n_tab_ood - 0.22, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax4.text(
        0.51,
        n_tab_ood - 0.08,
        "Multimodal wrong-image record mismatch (0 labels)",
        fontsize=7.9,
        color="#475569",
        style="italic",
        va="top",
    )

    for i, (t_v, b_v) in enumerate(zip(tj_ood, base_ood)):
        ax4.text(
            t_v + 0.008,
            y_d[i] - h_d / 2,
            f"{t_v:.3f}",
            va="center",
            ha="left",
            fontsize=7.9,
            fontweight="bold",
            color="#0F172A",
        )
        ax4.text(
            b_v + 0.008,
            y_d[i] + h_d / 2,
            f"{b_v:.3f}",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#9A3412",
        )

    ax4.set_yticks(y_d)
    ax4.set_yticklabels(lbl_d, fontsize=8.8)
    ax4.set_ylim(y_d[-1] + 1.55, -0.75)
    ax4.set_xlim(0.45, 1.12)
    ax4.set_xlabel("OOD Detection AUROC (↑ higher is better; TabJEPA uses 0 labels)", fontsize=9.0)
    ax4.set_title(
        "D. Zero-Label OOD Detection: TabJEPA vs. XGBoost & Linear Baselines",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        pad=9,
    )
    ax4.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=7.8)

    fig.suptitle(
        "TabJEPA vs. XGBoost & LightGBM — Clean Accuracy, Missing Data, Calibration-Drift TTA & Zero-Label OOD",
        fontsize=13.8,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.962))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_file = FIG_DIR / "tabjepa_overview_vs_xgboost.png"
    fig.savefig(out_file, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_file}")


if __name__ == "__main__":
    main()
