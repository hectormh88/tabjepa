"""Generate clean English benchmark figure for the `tabjepa` README from JSON results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"
FIG_DIR = BENCH_DIR.parent / "docs" / "figures"


def main() -> None:
    s6 = json.loads((RESULTS_DIR / "bench_standard6.json").read_text(encoding="utf-8"))["datasets"]
    un = json.loads((RESULTS_DIR / "bench_unseen.json").read_text(encoding="utf-8"))["datasets"]

    # Unified ordered list: 6 Standard + 3 Unseen OpenML
    ordered = [
        ("Helena (100-cls)", s6["helena"], False),
        ("ALOI (1000-cls)", s6["aloi"], False),
        ("Higgs (28D)", s6["higgs"], False),
        ("Jannis (54D)", s6["jannis"], False),
        ("Adult (14D)", s6["adult"], False),
        ("California (Reg.)", s6["california"], False),
        ("Credit Default*", un["credit-default"], True),
        ("Diamonds* (Reg.)", un["diamonds"], True),
        ("Bank Marketing*", un["bank-marketing"], True),
    ]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 7.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    # ---------------- Panel A: Clean Performance Delta vs XGBoost ----------------
    labels = [x[0] for x in ordered]
    y_pos = np.arange(len(ordered))
    # Insert slight visual gap between Standard 6 (0..5) and Unseen 3 (6..8)
    y_pos = np.where(y_pos >= 6, y_pos + 0.55, y_pos.astype(float))

    tj_delta: list[float] = []
    hyb_delta: list[float] = []
    lgb_delta: list[float] = []
    raw_annots: list[str] = []

    for _, d, _ in ordered:
        if d["task_type"] == "regression":
            xgb_r = d["xgboost"]["clean"]["rmse"]
            tj_r = d["tabjepa_pure"]["clean"]["rmse"]
            hyb_r = d["tabjepa_hybrid"]["clean"]["rmse"]
            lgb_r = d["lightgbm"]["clean"]["rmse"]
            # Positive % = lower RMSE (better) than XGBoost
            tj_delta.append((xgb_r - tj_r) / xgb_r * 100.0)
            hyb_delta.append((xgb_r - hyb_r) / xgb_r * 100.0)
            lgb_delta.append((xgb_r - lgb_r) / xgb_r * 100.0)
            raw_annots.append(
                f"RMSE {tj_r:.2f}" if tj_r > 10 else f"RMSE {tj_r:.3f}"
            )
        else:
            xgb_a = d["xgboost"]["clean"]["accuracy"] * 100.0
            tj_a = d["tabjepa_pure"]["clean"]["accuracy"] * 100.0
            hyb_a = d["tabjepa_hybrid"]["clean"]["accuracy"] * 100.0
            lgb_a = d["lightgbm"]["clean"]["accuracy"] * 100.0
            tj_delta.append(tj_a - xgb_a)
            hyb_delta.append(hyb_a - xgb_a)
            lgb_delta.append(lgb_a - xgb_a)
            raw_annots.append(f"{tj_a:.2f}%")

    # Clip extreme negative bars at -8.0 so the [-8, +8] comparison zone stays crystal clear
    CLIP_MIN = -8.0
    tj_plot = [max(CLIP_MIN, v) for v in tj_delta]
    hyb_plot = [max(CLIP_MIN, v) for v in hyb_delta]
    lgb_plot = [max(CLIP_MIN, v) for v in lgb_delta]

    h = 0.25
    ax1.axvline(0.0, color="#334155", linestyle="--", linewidth=1.2, zorder=2)
    b_tj = ax1.barh(
        y_pos - h,
        tj_plot,
        height=h,
        color="#2563EB",
        label="TabJEPA (pure neural, auto)",
        zorder=3,
    )
    ax1.barh(
        y_pos,
        hyb_plot,
        height=h,
        color="#0D9488",
        label="TabJEPA Hybrid (+fit_head)",
        zorder=3,
    )
    ax1.barh(
        y_pos + h,
        lgb_plot,
        height=h,
        color="#F59E0B",
        alpha=0.85,
        label="LightGBM",
        zorder=3,
    )

    # Subtle separator between Standard 6 and Unseen 3
    ax1.axhline(5.78, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax1.text(
        -8.3,
        5.90,
        "* Unseen OpenML datasets (zero tuning, raw DataFrames)",
        fontsize=8.4,
        color="#475569",
        style="italic",
        va="top",
    )

    for idx_i, (bar, delta, lbl) in enumerate(zip(b_tj, tj_delta, raw_annots)):
        x_val = bar.get_width()
        sign = "+" if delta >= 0 else ""
        unit = "%" if ordered[idx_i][1]["task_type"] == "regression" else " pp"
        txt = f"{sign}{delta:.2f}{unit} ({lbl})"
        if delta < CLIP_MIN:
            # Place clipped label cleanly inside the blue bar
            ax1.text(
                CLIP_MIN + 0.22,
                bar.get_y() + bar.get_height() / 2.0,
                txt,
                va="center",
                ha="left",
                fontsize=8.0,
                fontweight="bold",
                color="#FFFFFF",
            )
        else:
            ha = "left" if x_val >= 0 else "right"
            pad = 0.16 if x_val >= 0 else -0.16
            ax1.text(
                x_val + pad,
                bar.get_y() + bar.get_height() / 2.0,
                txt,
                va="center",
                ha=ha,
                fontsize=8.2,
                fontweight="bold" if delta > 0 else "normal",
                color="#1E3A8A" if delta > 0 else "#334155",
            )
        if lgb_delta[idx_i] < CLIP_MIN:
            ax1.text(
                CLIP_MIN + 0.22,
                y_pos[idx_i] + h,
                f"LGBM {lgb_delta[idx_i]:.1f} pp (clipped)",
                va="center",
                ha="left",
                fontsize=7.6,
                color="#78350F",
                fontweight="bold",
            )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(-8.8, 11.5)
    ax1.set_xlabel("Gain vs. XGBoost Baseline (+pp Accuracy or +% RMSE reduction)", fontsize=9.5)
    ax1.set_title(
        "A. Clean Test Performance vs. XGBoost (0.0 = XGBoost)",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.4)

    # ---------------- Panel B: 40% MCAR Missing Features (Zero Retraining) ----------------
    cls_ordered = [x for x in ordered if x[1]["task_type"] != "regression"]
    cls_labels = [x[0] for x in cls_ordered]
    y2 = np.arange(len(cls_ordered), dtype=float)
    y2 = np.where(y2 >= 5, y2 + 0.45, y2)

    tj_m = [x[1]["tabjepa_pure"]["missing_40pct"]["accuracy"] * 100.0 for x in cls_ordered]
    lgb_m = [x[1]["lightgbm"]["missing_40pct"]["accuracy"] * 100.0 for x in cls_ordered]
    xgb_m = [x[1]["xgboost"]["missing_40pct"]["accuracy"] * 100.0 for x in cls_ordered]

    h2 = 0.25
    b2_tj = ax2.barh(y2 - h2, tj_m, height=h2, color="#2563EB", label="TabJEPA (auto missing)", zorder=3)
    ax2.barh(y2, lgb_m, height=h2, color="#F59E0B", alpha=0.85, label="LightGBM (native NaN)", zorder=3)
    ax2.barh(y2 + h2, xgb_m, height=h2, color="#EF4444", alpha=0.85, label="XGBoost (native NaN)", zorder=3)

    ax2.axhline(4.72, color="#94A3B8", linestyle=":", linewidth=1.1)
    for bar, v_tj, v_xgb in zip(b2_tj, tj_m, xgb_m):
        diff = v_tj - v_xgb
        ax2.text(
            v_tj + 1.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v_tj:.1f}% (+{diff:.1f} vs XGB)",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color="#1E3A8A",
        )

    ax2.set_yticks(y2)
    ax2.set_yticklabels(cls_labels, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 128)
    ax2.set_xlabel("Test Accuracy under 40% Random Missing Cells (%, Zero Retraining)", fontsize=9.5)
    ax2.set_title(
        "B. 40% Missing Features Resilience (Zero Retraining)",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5)

    fig.suptitle(
        "TabJEPA v0.2.0 (preset='auto', readout='auto') vs. XGBoost & LightGBM — 9 Real-World Datasets",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_file = FIG_DIR / "tabjepa_benchmark_9datasets.png"
    fig.savefig(out_file, dpi=220)
    plt.close(fig)
    print(f"Saved figure: {out_file}")


if __name__ == "__main__":
    main()
