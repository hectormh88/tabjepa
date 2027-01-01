# `tabjepa`

**Self-supervised Tabular Joint-Embedding Predictive Architecture (`TabJEPA`) with an XGBoost / scikit-learn API — plus native self-supervised, calibration, and conformal superpowers gradient-boosted trees cannot offer.**

[![PyPI](https://img.shields.io/pypi/v/tabjepa.svg)](https://pypi.org/project/tabjepa/)
[![CI](https://github.com/hectormh88/tabjepa/actions/workflows/ci.yml/badge.svg)](https://github.com/hectormh88/tabjepa/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/hectormh88/tabjepa/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://github.com/hectormh88/tabjepa/blob/main/pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org)

`tabjepa` distills empirical laws discovered across **500+ controlled tabular JEPA experiments** ([`t-jepa-sadl-benchmark`](https://github.com/hectormh88/t-jepa-sadl-benchmark)) and 2025–2026 tabular & JEPA breakthroughs (**`LeJEPA / SIGReg`**, **`SADL`**, **`Tail-Aware PLE` & `PLR`**, **`TabM` BatchEnsemble**, **`HL-Gauss`**, **`Var-T-JEPA`**, **`360°-JEPA`**, **`CARE`**, **`JEPA-Loc`**, **`S²-JEPA`**) into a clean, modular PyTorch library designed to **rival XGBoost & LightGBM while adding 6 native self-supervised superpowers**:

1. **Reusable semi-supervised pretraining & joint co-training (`pretrain()` → `fit_head()`, `X_unlabeled`, `readout="joint_jepa"`):** Pretrain once on unlabeled rows (with VRAM-safe streaming on large tables), attach multiple heads via `clone_pretrained().fit_head()`, or keep the JEPA predictor and `X_unlabeled` live during supervised training via `readout="joint_jepa_auto"` (new in `v0.4.0`).
2. **Unsupervised Test-Time Adaptation under calibration/sensor drift (`adapt()`, `reset_adaptation()` — new in `v0.4.0`):** Adapt the encoder to measurement/scale/offset distribution shift with **zero shifted labels** using the frozen JEPA world-model predictor + latent moment alignment — beating unadapted XGBoost on **15/16 shifted runs across 8 datasets (`−1.4%` to `−53.3%` lower error)**.
3. **Native missing values at inference (`NaN`), with zero retraining:** When 40% of cells drop out unexpectedly at inference, `tabjepa v0.2` beats XGBoost and LightGBM models **trained only on complete data** on 9/9 datasets. Against an XGBoost that also saw missing values during training, the default `readout="auto"` loses, whereas `readout="masked_blend"` (`v0.3`) wins on 6/8 datasets tested and ties on 2, and `readout="joint_jepa_auto"` (`v0.4`) beats XGBoost on 13/14 semi-supervised 500-label runs with 40% missing cells.
4. **Zero-label OOD, structural column & amplitude-gated health diagnostics (`ood_score()`, `column_diagnostics()`, `representation_health()`):** `SIGReg + EMA` (with `no_dropout` regularization hardening in `v0.4.0`) and `JEPA-Loc` deliver **`0.82–1.000` OOD AUROC** across real datasets before seeing a single label.
5. **Calibrated uncertainty, quantiles & guaranteed Conformal Prediction (`predict_uncertainty()`, `predict_quantiles()`, `predict_interval()`, `predict_set()`):** Parameter-efficient `TabM` ensembling + `HL-Gauss` distributional regression + automatic Temperature Scaling (`ECE 0.005–0.025`) + finite-sample Split Conformal Prediction hitting **`88.9%–91.6%` empirical coverage** at `alpha=0.10`.
6. **Self-sparsifying embeddings & similarity search (`S²-JEPA`):** Produces ~90–95% sparse CSR row vectors for exact nearest-neighbor retrieval, lookalike search, and tabular RAG.

![TabJEPA v0.2.0 9-Dataset Benchmark vs. XGBoost & LightGBM](https://raw.githubusercontent.com/hectormh88/tabjepa/main/docs/figures/tabjepa_benchmark_9datasets.png)

*Panel B: XGBoost and LightGBM were trained on complete data only and first met `NaN` at test time.*

---

## Installation

```bash
# Core library (PyTorch + NumPy + SciPy + scikit-learn)
pip install tabjepa

# With pandas DataFrame support and XGBoost (needed by the `masked_blend` and `hybrid_xgb` readouts)
pip install "tabjepa[all]"
```

With [`uv`](https://docs.astral.sh/uv/):

```bash
uv add tabjepa
# Or with pandas + xgboost extras:
uv add "tabjepa[all]"
```

From source (development & benchmarks):

```bash
git clone https://github.com/hectormh88/tabjepa.git
cd tabjepa
uv venv && uv pip install -e ".[dev,bench]"
```

---

## Quickstart (XGBoost / scikit-learn Ergonomics)

```python
from tabjepa import TabJEPAClassifier, TabJEPARegressor

# 1. Familiar fit/predict API with transparent empirical `auto` rules
model = TabJEPAClassifier(
    preset="auto",           # Tail-Aware PLE / PLR, SIGReg+EMA, T/d phase law, CARE, TF32 parity
    readout="auto",          # TabM BatchEnsemble tournament (frozen_tabm, lp_ft_tabm, lp_ft_tabm_skip)
    calibrate=True,          # Automatic Temperature Scaling + Split Conformal calibration
    class_weight="balanced", # Optional class balancing & sample_weight support
)

# Accepts pandas DataFrames or NumPy arrays, mixed num/cat columns, NaNs, and X_unlabeled:
model.fit(X_train, y_train, X_unlabeled=X_unlabeled, eval_set=(X_val, y_val))
print(model.explain_config())

# 2. Calibrated predictions, uncertainty, conformal sets & native feature importances
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)              # Temperature-calibrated probabilities
unc    = model.predict_uncertainty(X_test)        # TabM epistemic disagreement std
sets90 = model.predict_set(X_test, alpha=0.10)    # Conformal prediction sets (90% coverage guarantee)
importances = model.feature_importances_          # shape (D,), sums to 1.0

# 3. Distributional regression with HL-Gauss + adaptive conformal intervals
reg = TabJEPARegressor(preset="auto", readout="auto")
reg.fit(X_tr_reg, y_tr_reg)
y_hat, y_std = reg.predict(X_te_reg, return_std=True)
q05, q50, q95 = reg.predict_quantiles(X_te_reg, quantiles=(0.05, 0.50, 0.95)).T
y_pt, lo90, hi90 = reg.predict_interval(X_te_reg, alpha=0.10)

# 4. Native JEPA superpowers on the exact same model
ood_scores = model.ood_score(X_test)              # JEPA-Loc zero-label anomaly score
health     = model.representation_health(X_test)  # dead_dims_pct + amplitude-gated RankMe (v0.4)
col_report = model.column_diagnostics(X_test)     # per-column predictability + importance
sparse_emb = model.encode(X_test, sparse=True)    # S²-JEPA ~92% sparse embeddings
indices, sims = model.search(X_test, k=10)        # exact cosine similarity retrieval

# 5. Single-file serialization (weights, PLE/PLR/OOF-TE preprocessor, HL-Gauss, calibration, conformal, OOD, sparse index)
model.save_model("my_model.tjepa")
loaded = TabJEPAClassifier.load_model("my_model.tjepa")

# 6. Joint semi-supervised JEPA co-training & zero-label Test-Time Adaptation (v0.4, opt-in)
semi = TabJEPAClassifier(readout="joint_jepa").fit(X_labeled, y_labeled, X_unlabeled=X_unlabeled)
adapted = semi.adapt(X_shifted_unlabeled, inplace=False)  # 0 labels from shifted domain!
y_shift_pred = adapted.predict(X_shifted_unlabeled)

# 7. Missing-aware ensemble readout (v0.3, opt-in, needs tabjepa[xgb])
best = TabJEPAClassifier(readout="masked_blend").fit(X_train, y_train)
best.predict_proba(X_with_nans)                   # any subset of columns may be NaN, no retraining
```

### Multi-Task Pretraining (`pretrain()` once → `fit_head()` many) & `Pipeline`

```python
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

# Pretrain once on unlabeled data (zero labels required!)
backbone = TabJEPAClassifier(preset="auto").pretrain(X_unlabeled)
anomalies = backbone.ood_score(X_new)  # works before any labels exist

# Reuse the pretrained backbone across multiple downstream tasks in seconds
clf_churn = backbone.clone_pretrained(TabJEPAClassifier).fit_head(X_tr, y_churn)
reg_ltv   = backbone.clone_pretrained(TabJEPARegressor).fit_head(X_tr, y_ltv)

# Full scikit-learn Pipeline / cross_val_score / GridSearchCV compatibility
pipe = Pipeline([("tabjepa", TabJEPAClassifier(preset="fast", readout="frozen_tabm"))])
scores = cross_val_score(pipe, X, y, cv=3)
```

---

## Modular Knobs & Empirical `auto` Rules

Because no single self-supervised objective or tokenizer is universally optimal across every tabular regime (compact vs. high-dimensional, zero-inflated vs. dense, classification vs. regression), `tabjepa` exposes every validated mechanism as a clean parameter alongside a transparent `preset="auto"` resolver:

| Parameter | Options | Empirical `"auto"` Default |
|---|---|---|
| `num_embedding` | `"auto"`, `"ple"`, `"plr"`, `"linear"` | `"plr"` (Quantile-Normal + Periodic Fourier) for wider classification ($D > 16$, $n_{\text{num}} \ge 8$); `"ple"` (Tail-Aware Piecewise Linear, 32 bins) for compact/regression tables ($N \ge 1000$); `"linear"` for $N < 1000$ or all-categorical. |
| `anti_collapse` | `"auto"`, `"sigreg"`, `"sadl"`, `"sadl_sigreg"`, `"visreg"`, `"none"` | `"sigreg"` (`LeJEPA` Epps-Pulley `SIGReg` + EMA, faster + stronger accuracy & OOD) on classification & wide tables; `"sadl"` (`VISReg` + capacity matching with detached ridge scale) on compact low-D regression ($D \le 16$). |
| `use_no_dropout_reg` | `bool` (default `True`) | Disables `Dropout` and attention dropout during the unmasked `SADL`/`SIGReg` pass (`v0.4.0`, `SADL#16` hardening) so regularized geometry matches `.eval()` with zero overhead. |
| `mask_strategy` | `"uniform"`, `"corr_block"` | `"uniform"` by default; `"corr_block"` (`v0.4.0`, opt-in) clusters correlated numerical columns to mask collinear twins together on wide tables ($D \ge 50$). |
| `target_loss` | `"ln_l1"`, `"mse"`, `"variational"` | `"ln_l1"` (parameter-free `LayerNorm` + L1); `"variational"` enables `Var-T-JEPA` heteroscedastic $\beta$-NLL pretraining & NLL OOD scoring. |
| `visible_weight` | `"auto"` or `float` | `0.5` when $T/d \le 0.25$ (`P2B`), `0.0` when $T/d > 0.25$ (`P2A` — avoids visible-echo contraction). |
| `feature_suppression` | `"auto"`, `"none"`, `"care"`, `"diff_mask"`, `"cib"`, `"anchor"`, `"care_diff"` | `"care"` on predominantly numeric dense tables ($\ge 75\%$ num, $D \ge 16$, $T/d \le 0.30$, `zero_frac < 0.30`), `"none"` otherwise. |
| `readout` | `"auto"`, `"frozen_tabm"`, `"lp_ft_tabm"`, `"lp_ft_tabm_skip"`, `"joint_jepa"`, `"joint_jepa_skip"`, `"joint_jepa_auto"`, `"masked_blend"`, `"masked_auto"`, `"masked_tabm"`, `"masked_tabm_gentle"`, `"frozen_mlp"`, `"lp_ft"`, `"lp_ft_skip"`, `"hybrid_xgb"` | Compares `frozen_tabm`, pure-`fp32` `lp_ft_tabm`, and `lp_ft_tabm_skip` on validation (+ `hybrid_xgb` if `include_hybrid_in_auto=True`). Both `joint_jepa*` (`v0.4`) and `masked_*` (`v0.3`) are opt-in: `"auto"` never selects them. |
| `jepa_cotrain_weight` | `float` (default `0.15`) | Weight of the live JEPA predictor + regularizer branch inside `readout="joint_jepa*"` (`0.25` works well for few-label semi-supervised learning). |
| `regression_loss` | `"auto"`, `"hl_gauss"`, `"mse"` | `"hl_gauss"` (51-bin Gaussian-smoothed histogram loss) on regression: bounded NaN resilience, `-23%` tighter conformal intervals, and native `predict_quantiles()`. |
| `calibrate` | `bool` (default `True`) | Fits post-hoc Temperature Scaling (classification) and Split Conformal calibration scores on the validation split. |
| `missing_strategy` | `"auto"`, `"latent"`, `"median"` | `"latent"` (in-distribution JEPA predictor imputation) for $D \ge 12$ non-sparse tables, `"median"` otherwise. |
| `class_weight` | `None`, `"balanced"`, `dict` | `None`; also supports per-row `sample_weight` in `.fit()` and `.fit_head()`. |
| `vram_stream_threshold_mb` | `float` (default `256.0`) | Streams pinned CPU tensors to GPU automatically when tables exceed the VRAM threshold. |

Need automated search over pretraining objectives as well? Use `model.auto_tune(X, y, time_budget_sec=300)` to benchmark `sigreg`/`sadl` × `none`/`care` on validation and keep the winner.

---

## JEPA-Centric Upgrades (new in `v0.4.0`)

`v0.4.0` strengthens the **JEPA mechanism itself** across 177 controlled GPU runs on 9 real datasets (including 2 unseen confirmation datasets, `taiwanese-bankruptcy` $D=94$ and `heloc` $D=23$), audited strictly against `pretrain_epochs=0` (`no_jepa`) and `v0.3.0`.

### 1. Unsupervised JEPA Test-Time Adaptation (`adapt()` / `reset_adaptation()`)

When production tables experience **calibration, scale, offset, or sensor drift** with **zero labels from the shifted domain**, static models (XGBoost, LightGBM, CatBoost, unadapted neural nets) degrade sharply. `model.adapt(X_unlabeled_shifted)` adapts only early encoder layers (tokenizer + `LayerNorm`s) while keeping the source JEPA predictor and readout head frozen, combining:
1. Frozen-predictor JEPA cross-column consistency,
2. Source-manifold latent token moment alignment (`tta_tok_mu_`, `tta_tok_std_`),
3. Lightweight `SIGReg` anti-collapse inside `no_dropout`, and an $L_2$ anchor to pre-adaptation weights $\theta_0$.

**Calibration-drift benchmark (50% of numeric columns shifted in scale/bias + noise, 0 shifted labels, 16 runs / 8 datasets, logloss or RMSE ↓):**

| Dataset ($n$ partitions) | XGBoost *(unadapted)* | TabJEPA *(unadapted)* | `align_only` *(ablation)* | **`adapt()` full *(JEPA + align)*** | Full vs. XGBoost | Full vs. Unadapted | JEPA Predictor Lift *(Full vs. `align_only`)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `superconductivity` ($n=1$) | `33.5931` | `16.6475` | **`14.7856`** | `15.7021` | **-53.3%** | **-5.7%** | `+6.2%` |
| `california` ($n=3$) | `1.3491` | `1.1817` | `0.6850` | **`0.6843`** | **-49.3%** | **-42.1%** | **-0.1%** |
| `taiwanese-bankruptcy` *(unseen, $n=3$)* | `0.1034` | `0.0855` | **`0.0853`** | `0.0859` | **-17.0%** | `+0.5%` | `+0.6%` |
| `helena` ($n=1$) | `3.2445` | `3.6955` | `2.8937` | **`2.7249`** | **-16.0%** | **-26.3%** | **-5.8%** |
| `jannis` ($n=1$) | `0.8761` | `1.4004` | `0.7515` | **`0.7429`** | **-15.2%** | **-47.0%** | **-1.2%** |
| `higgs` ($n=1$) | `0.6688` | `0.6942` | `0.6109` | **`0.6028`** | **-9.9%** | **-13.2%** | **-1.3%** |
| `heloc` *(unseen, $n=3$)* | `0.5797` | `0.5862` | `0.5545` | **`0.5536`** | **-4.5%** | **-5.6%** | **-0.2%** |
| `polish-bankruptcy` ($n=3$) | `0.1838` | `0.4316` | **`0.1808`** | `0.1812` | **-1.4%** | **-58.0%** | `+0.2%` |

- **Scoreboard:** `adapt()` beats unadapted XGBoost on **15/16 runs (8/8 datasets by mean)** and unadapted TabJEPA on **14/16 runs**.
- **Honest ablation:** Moment alignment (`align_only`) drives most of the scale/offset recovery, while the frozen **JEPA predictor adds further gains on 5/8 datasets** (`helena -5.8%`, `higgs -1.3%`, `jannis -1.2%`, `heloc -0.2%`, `california -0.1%`).
- **Important applicability boundary:** On **natural geographic extrapolation** (`california` trained on North, tested on South where latitude legitimately alters $P(y \mid x)$), `adapt()` worsens RMSE (`0.5122 → 0.6078`). Use `adapt()` specifically for **measurement/calibration/sensor drift** (opt-in, reversible via `reset_adaptation()` or `inplace=False`), and pair it with pure-encoder readouts (`joint_jepa`, `masked_tabm_gentle`, `lp_ft_tabm`, `frozen_tabm`).

### 2. True Joint Semi-Supervised Co-Training (`readout="joint_jepa" | "joint_jepa_skip" | "joint_jepa_auto"`)

Instead of pretraining once and risking fine-tuning forgetting (or discarding $y$-relevant directions during pure JEPA pretraining, `arXiv:2612.26987`), `joint_jepa` keeps the **real `TabularJEPAPredictor` Transformer, EMA target encoder, and `SIGReg`/`SADL` live** during supervised training — continuously drawing unlabeled batches from `X_unlabeled` (both in `.fit()` and `.fit_head(..., X_unlabeled=...)`) and keeping the encoder and predictor synchronized for OOD and TTA.

- **Semi-supervised few-label regime (`500` labeled rows — `1,000` on 100-class Helena — + all remaining train rows as `X_unlabeled`, 14 runs / 8 datasets):** `joint_jepa_auto` beats **XGBoost on 9/14 clean and 13/14 at 40% missing**, beats the strict **`pretrain_epochs=0` (`no_jepa`) control on 11/14 clean and 9/14 missing**, and beats **`v0.3` (`masked_auto`) on 8/14 clean and 9/14 missing** (on unseen `taiwanese-bankruptcy`: pure `joint_jepa` reaches `0.0892` vs. `0.0923` `v0.3`, `0.0945` `no_jepa`, and `0.0932` XGBoost).
- **100% labels:** `joint_jepa` beats `v0.3` `masked_tabm_gentle` on 4/7 clean and 5/7 missing datasets while synchronizing the predictor for `adapt()`, though `masked_tabm_gentle` (`enc_lr=5e-5`) retains a ~0.7–1.0% edge on `helena` and `jannis`.

### 3. Non-BN Regularization Hardening (`use_no_dropout_reg=True`, default) & `representation_health()`

Motivated by the non-BatchNorm `.train()` vs. `.eval()` dropout capacity illusion documented in [`zju3dv/SADL#16`](https://github.com/zju3dv/SADL/issues/16) and [`thahoa04/streamsadl`](https://github.com/thahoa04/streamsadl):
- **`use_no_dropout_reg=True` (now default):** Disables `Dropout` and `MultiheadAttention.dropout` during the unmasked `SADL`/`SIGReg` pass with **0% runtime overhead**. Across **16 paired runs / 8 datasets**: wins **10/16** clean loss, **11/16** at 40% missing, and **12/16** wins/ties on zero-label OOD ColSwap (`taiwanese +0.94 pp`, `higgs +1.02 pp`, `adult +0.85 pp`), with `0.0%` dead dims.
- **`SADLRegularizer` numerical hardening:** Detaches `scale_h` / `scale_z` and normalizes covariance scale before Cholesky.
- **`model.representation_health(X)`:** Reports `dead_dims_pct`, `mean_dim_std`, `rankme`, and amplitude-gated `gated_rankme` (catching silent micro-amplitude collapse that fools raw scale-invariant `RankMe`).

### 4. Correlation-Block Feature Masking (`mask_strategy="corr_block"`, opt-in) & High-Cardinality OOF Target Encoding

- **`mask_strategy="corr_block"` (opt-in):** Groups collinear numerical columns via unsupervised hierarchical clustering ($1 - |R|$) so correlated twins are masked together during JEPA pretraining. Improves mean clean loss on **3/4 wide tables ($D \ge 50$)** (`jannis -0.97%`, unseen `taiwanese-bankruptcy -0.83%`, `superconductivity -0.59%`), but hurts narrow tables ($D \le 28$) and reduces zero-label OOD ColSwap (`-6` to `-14 pp`), so it remains opt-in rather than default.
- **High-cardinality categorical encoding (`> 128` categories, automatic during `fit`):** `TabularPreprocessor` now appends leak-free 5-fold out-of-fold empirical-Bayes smoothed target encoding alongside category frequency (pure NumPy lookup tables serialized in `.tjepa`, with dedicated missing and unseen-category prior buckets). Reduces loss on `amazon-access` by **`-7.1%` clean / `-6.6%` missing**, `marketing-campaign` `-1.2%`, and `diabetes130` `-0.3%`, with zero regressions.

---

## Missing-Aware Readouts (added in `v0.3.0`)

Two new readouts for tables that may arrive with missing cells. Both are opt-in: **`readout="auto"` is unchanged, so upgrading alone does not change your results.**

| `readout` | What it does |
|---|---|
| `"masked_auto"` | Trains encoder and TabM head end to end while hiding random columns behind a learned per-column mask token. Fits two profiles (`"masked_tabm"` and `"masked_tabm_gentle"`, which stays close to the pretrained encoder) and keeps the better one on validation. |
| **`"masked_blend"`** *(recommended)* | `"masked_auto"` averaged with an XGBoost trained on the data plus a copy with 40% missing cells. One blending weight, chosen on validation. Needs `tabjepa[xgb]`. |

**`masked_blend` vs. a tuned XGBoost**, 8 datasets × 5 random partitions. The rival is tuned on validation (31 configurations; 13 on Jannis, 9 on Helena). With missing cells, the rival is trained on the data plus ten copies of it, each with a different random 40% of the cells missing. *Δ loss* is the relative change in test log loss (squared error in regression), negative is better, with a 95% interval across partitions; bold means the whole interval favours `masked_blend`.

| Dataset | XGBoost, complete data | `masked_blend` | Δ loss | XGBoost, 40% missing | `masked_blend` | Δ loss |
|---|---:|---:|---:|---:|---:|---:|
| Helena | `37.87%` | `41.21%` | **-6.9% [-7.4, -6.5]** | `30.19%` | `34.54%` | **-8.4% [-9.0, -7.9]** |
| Jannis | `72.37%` | `74.56%` | **-6.4% [-7.2, -5.6]** | `66.80%` | `70.06%` | **-7.5% [-7.9, -7.1]** |
| Higgs | `73.11%` | `73.50%` | **-1.3% [-1.8, -0.7]** | `67.34%` | `67.68%` | **-0.5% [-0.7, -0.4]** |
| Adult | `87.17%` | `87.28%` | -0.0% [-0.8, +0.8] | `84.22%` | `84.32%` | +0.1% [-1.0, +1.1] |
| Bank Marketing | `90.86%` | `91.19%` | **-4.3% [-4.8, -3.8]** | `89.81%` | `89.86%` | **-1.2% [-2.2, -0.2]** |
| Credit Default | `82.12%` | `82.06%` | **-0.4% [-0.7, -0.0]** | `81.14%` | `81.29%` | **-0.8% [-1.2, -0.5]** |
| California *(RMSE ↓)* | `0.3855` | `0.3673` | **-9.1% [-12.9, -5.4]** | `0.6074` | `0.6086` | +0.4% [-2.6, +3.4] |
| Diamonds *(RMSE ↓)* | `534.1` | `517.3` | **-6.2% [-8.4, -4.0]** | `1190.5` | `1177.7` | **-2.1% [-3.9, -0.4]** |

- **Complete data:** wins on 7/8, ties on Adult. On Credit Default the loss is lower but accuracy is not. **40% missing cells:** wins on 6/8, ties on Adult and California.
- **Correction (2026-12-24):** this README used to say 8/8 with missing cells. That rival had seen a single masked copy of the data. Ten copies cut its loss by 8.8% on California, 5.7% on Diamonds and 0.2–1.2% on the rest. With complete data, if the rival may also use those copies, Adult goes from a tie to a slight loss (`+0.2%`); the other seven results hold.
- **vs. `v0.2` `readout="auto"`:** better on 8/8 with missing cells. On complete data it is better on 6/8, tied on Higgs and slightly worse on Jannis (`+1.1%` loss).
- **Alone (`masked_auto`, no XGBoost):** wins on 5/8 with complete data (loses on Adult, `+1.4%`) and on 5/8 with missing cells (ties on Adult, Bank Marketing and California).
- **Cost:** two fine-tuning runs plus one XGBoost. On Adult (one GPU), `masked_auto` took 133 s and `auto` 129 s; the XGBoost added about 3 s.

*Limits:* these are the same tables used to design the readouts, only split differently. Missing cells are removed at random, which real data rarely matches. In regression, conformal intervals cover about 76% instead of 90% when 40% of the cells are missing (measured on `masked_tabm`).

---

## Live Benchmark Results — 9 Real-World Datasets (`v0.2.0` vs. `v0.1.0`, XGBoost & LightGBM)

All numbers below were produced directly by running `tabjepa v0.2.0` (`preset="auto"`, `readout="auto"`, **zero manual hyperparameter tuning**) against XGBoost and LightGBM on identical train/val/test splits (`seed=0`, see [`benchmarks/run_benchmarks.py`](https://github.com/hectormh88/tabjepa/blob/main/benchmarks/run_benchmarks.py)):

| Suite | Dataset (Task, Schema) | `v0.2` Auto Recipe | **TabJEPA v0.2 (pure)** | `v0.1.0` | **XGBoost** | **LightGBM** | **40% Missing (`v0.2` vs. `XGB` / `LGBM` trained on complete data)** | **OOD (`Noise` / `Swap`)** |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Standard | **Helena** *(100-cls, 27n)* | `PLR + SIGReg + lp_ft_tabm` | **`41.20%`** *(Bal 28.7%)* | `38.62%` | `36.95%` | `32.30%` | **`23.91%`** vs. `11.38%` / `4.52%` | **`1.000` / `1.000`** |
| Standard | **ALOI** *(1000-cls, 128n)* | `PLR + SIGReg + lp_ft_tabm_skip` | **`97.34%`** *(ECE 0.005)* | `96.67%` | `95.29%` | `66.07%`* | **`51.69%`** vs. `22.57%` / `13.68%` | **`0.999` / `0.667`** |
| Standard | **Jannis** *(4-cls, 54n)* | `PLR + SIGReg + lp_ft_tabm` | **`74.27%`** *(Bal **59.9%**)* | `71.50%` | `71.57%` | `72.00%` | **`58.98%`** vs. `45.47%` / `50.81%` | **`1.000` / `1.000`** |
| Standard | **Higgs** *(Bin, 24n+4c)* | `PLR + SIGReg + CARE + tabm_skip` | **`72.72%`** *(AUC **0.8145**)* | `72.55%` | `72.07%` *(0.8026)* | `72.29%` *(0.8027)* | **`65.15%`** vs. `54.06%` / `57.23%` | **`0.828` / `0.893`** |
| Standard | **Adult** *(Bin, 6n+8c)* | `PLE + SIGReg + lp_ft_tabm_skip` | `86.84%` *(Hyb **87.27%**)* | `85.71%` | `87.12%` | `86.94%` | **`83.11%`** vs. `45.14%` / `80.18%` | **`0.821` / `0.850`** |
| Standard | **California** *(Reg, 8n)* | `PLE + SADL + HL-Gauss + tabm_skip` | `0.3921` *(R² 0.8516)* | `0.4400` | `0.3906` | **`0.3904`** | **`0.960`** vs. `1.409` / `1.378` *(RMSE ↓)* | **`0.918` / `0.985`** |
| **Unseen** | **Diamonds** *(Reg, 6n+3c)* | `PLE + SADL + HL-Gauss + tabm_skip` | **`543.58`** *(R² **0.9814**)* | `564.04` | `578.35` | `557.79` | **`2608`** vs. `7387` / `2846` *(**2.83×** ↓)* | **`0.950` / `0.999`** |
| **Unseen** | **Bank Mktg** *(Bin, 7n+9c)* | `PLE + SIGReg + lp_ft_tabm_skip` | **`90.98%`** *(AUC **0.9359**)* | `90.47%` | `90.83%` *(0.9339)* | `91.11%` *(0.9349)* | **`88.68%`** vs. `44.82%` / `88.62%` | **`0.896` / `0.718`** |
| **Unseen** | **Credit Def.** *(Bin, 23n)* | `PLR + SIGReg + CARE + tabm_skip` | **`82.04%`** *(AUC **0.7669**)* | `82.44%` | `82.02%` *(0.7615)* | `82.22%` *(0.7602)* | **`80.38%`** vs. `68.76%` / `79.07%` | **`0.995` / `0.987`** |

*\*Note: On 1000-class `ALOI`, CPU LightGBM was capped at `n_estimators=80, lr=0.10` to keep runtime practical; GPU XGBoost ran up to `1000` trees.*

**Highlights from the 9-dataset evaluation (`v0.2.0`):**
- Pure neural `TabJEPA v0.2 (preset="auto")` **beats XGBoost on 7/9 datasets** — including **3/3 completely unseen OpenML datasets** (`Diamonds`, `Bank Marketing`, `Credit Default`) — and improves over `v0.1.0` on **8/9 datasets** (with `+2.77 pp` on Jannis, `+2.58 pp` on Helena, `+1.13 pp` on Adult, `-10.9%` RMSE on California, `-3.6%` RMSE on Diamonds).
- Under **40% random test-time missingness** (zero retraining), `TabJEPA v0.2` beats XGBoost and LightGBM **trained only on complete data** on 9/9 datasets. This does not hold against an XGBoost trained with missing values (next section).
- **Calibration & Conformal Prediction:** Automatic Temperature Scaling delivers **`0.0048–0.0249` ECE** across all 7 classification datasets, while Split Conformal Prediction hits **`88.9%–91.6%` empirical coverage** at `alpha=0.10` (and `97.3%` on `ALOI` with single-class sets).
- **Zero-label OOD (`JEPA-Loc`):** Reaches **`0.82–1.000` AUROC** on all 9 datasets without a single label.

### Missing values: a fairer comparison

*Correction (2026-12-22), about `readout="auto"`, the default in `v0.2` and `v0.3`.* Earlier versions of this README presented the 40%-missing results as a "9/9 clean sweep". The numbers are correct, but both GBDTs had never seen a missing value during training. We repeated the test on 8 of the 9 datasets (ALOI was not run) with 5 new random partitions each, against an XGBoost tuned on the training data plus a copy of it with 40% missing cells. `TabJEPA v0.2` had the higher test loss in **all 40 comparisons**:

| 40% missing cells (mean of 5 partitions) | TabJEPA v0.2 | XGBoost trained with missing values |
|---|---:|---:|
| Helena | `24.70%` | **`29.44%`** |
| Jannis | `60.11%` | **`66.48%`** |
| Higgs | `65.13%` | **`66.96%`** |
| Adult | `83.55%` | **`84.16%`** |
| Bank Marketing | `88.73%` | **`89.65%`** |
| Credit Default | `80.52%` | **`81.03%`** |
| California *(RMSE ↓)* | `0.992` | **`0.636`** |
| Diamonds *(RMSE ↓)* | `2691` | **`1226`** |

If you expect missing cells at inference, use `readout="masked_blend"`, or an XGBoost trained on the data plus several copies with different missing cells, which tied with it on 2 of 8 datasets. `readout="auto"` only helps when the missingness is unexpected and retraining is not possible.

### Honest Trade-Offs: When to Use `tabjepa` vs. GBDTs & Tabular Foundation Models

| Scenario | Recommended Tool | Why |
|---|---|---|
| Large/wide numeric tables, unlabeled rows (`X_unlabeled` + `joint_jepa`), calibration/sensor drift with zero shifted labels (`adapt()`), zero-label OOD monitoring (`JEPA-Loc`), multi-task pretraining reuse, missing values at inference (`masked_blend`), calibrated uncertainty/conformal sets, or tabular retrieval (`S²-JEPA`) | **`tabjepa`** | Provides native self-supervised capabilities (TTA, OOD, semi-supervised co-training, sparse retrieval) that GBDTs lack, beats unadapted XGBoost on 15/16 calibration-drift runs, and with `masked_blend` beats tuned XGBoost on 7/8 clean and 6/8 missing benchmarks. |
| Small-to-medium static i.i.d. tables (`N <= 30,000`) where pure supervised accuracy is the only goal and a large foundation model fits your latency/licensing budget | **Kumo Tabular / TabPFN-3.5** | Pretrained on millions of synthetic tables; in our own 18–19 dataset comparisons, foundation models outperform single-table scratch training on static small/medium i.i.d. datasets. |
| Ultra-fast CPU-only training (< 2s) or tiny clean tables (`N < 1,000`, zero missingness, no unlabeled data, no drift/OOD/uncertainty needs) | **XGBoost / LightGBM / CatBoost** | GBDTs train in ~0.2–2s on CPU with minimal overhead when self-supervised representation learning and GPU acceleration aren't needed. |

---

## Scientific Foundations & Acknowledgments

`tabjepa` is a clean-room PyTorch library building on ideas from the following open-source repositories and papers (see [`NOTICE`](https://github.com/hectormh88/tabjepa/blob/main/NOTICE) for full attributions):

* **T-JEPA:** Melo et al., *"T-JEPA: Augmentation-Free Self-Supervised Learning for Tabular Data"* (ICLR 2025, [arXiv:2410.05016](https://arxiv.org/abs/2410.05016), [`jose-melo/t-jepa`](https://github.com/jose-melo/t-jepa), MIT).
* **LeJEPA / SIGReg:** Balestriero & LeCun, *"LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics"* ([arXiv:2511.08544](https://arxiv.org/abs/2511.08544)).
* **TabM:** Gorishniy, Kotelnikov, Babenko, *"TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling"* (ICLR 2025, [arXiv:2410.24210](https://arxiv.org/abs/2410.24210), Apache-2.0).
* **PLE & PLR Numerical Embeddings:** Gorishniy, Rubachev, Babenko, *"On Embeddings for Numerical Features in Tabular Deep Learning"* (NeurIPS 2022, [arXiv:2203.05556](https://arxiv.org/abs/2203.05556), Apache-2.0).
* **HL-Gauss:** Imani & White (ICML 2018); Farebrother et al., *"Stop Regressing: Training Value Functions via Classification for Scalable Deep RL"* (ICML 2024, [arXiv:2403.03950](https://arxiv.org/abs/2403.03950)).
* **Var-T-JEPA:** Gögl et al., *"Var-JEPA: A Variational Formulation of the Joint-Embedding Predictive Architecture"* (ICML 2026, [arXiv:2603.20111](https://arxiv.org/abs/2603.20111)).
* **SADL:** Sun et al., *"SADL: On the Demand-Supply Geometry of Representation Collapse"* ([arXiv:2611.21596](https://arxiv.org/abs/2611.21596), [`zju3dv/SADL`](https://github.com/zju3dv/SADL), MIT).
* **StreamSADL & Non-BN Diagnostics (`SADL#16`):** [`thahoa04/streamsadl`](https://github.com/thahoa04/streamsadl) (MIT) & discussion on [`zju3dv/SADL#16`](https://github.com/zju3dv/SADL/issues/16) — `no_dropout` regularizer pass, detached ridge scale normalization, and amplitude-gated `RankMe` guard.
* **I-JEPA:** Assran et al., *"Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture"* (CVPR 2023, [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)) — multi-block semantic masking inspiration for `mask_strategy="corr_block"`.
* **360°-JEPA:** Zhang et al., *"360°-JEPA: Latent Prediction Is All You Need"* ([arXiv:2612.22573](https://arxiv.org/abs/2612.22573), [`DeepCybo-PhysAI/360-JEPA`](https://github.com/DeepCybo-PhysAI/360-JEPA), MIT).
* **T-JEPA + SADL Benchmark:** [`hectormh88/t-jepa-sadl-benchmark`](https://github.com/hectormh88/t-jepa-sadl-benchmark) (Apache-2.0).
* **CARE:** Kappiyath, Zhu, Yin, *"Mitigating Feature Suppression in JEPA through Temporal Discrimination and Difficulty Prediction"* ([arXiv:2612.16728](https://arxiv.org/abs/2612.16728)).
* **SphereShift-JEPA:** *"Difficulty-Guided Spherical Mask Shifting for Panoramic Representation Learning"* ([arXiv:2612.24306](https://arxiv.org/abs/2612.24306)).
* **CIB-JEPA:** *"Compress the Observation, Not the Representation: Context-Level Information Bottleneck for JEPA"* ([arXiv:2612.26729](https://arxiv.org/abs/2612.26729)).
* **Impossibility & Fixed-Target Antidote:** Chen, *"Why JEPA and LeJEPA Can Fail at Every Global Optimum"* ([arXiv:2612.26987](https://arxiv.org/abs/2612.26987), [`jsmy-CTH/why-jepa-can-fail`](https://github.com/jsmy-CTH/why-jepa-can-fail)).
* **JEPA-Loc:** *"Localizing Temporal Errors in AI-Generated Videos via JEPA Predictive Inconsistency"* ([arXiv:2612.05238](https://arxiv.org/abs/2612.05238)).
* **S²-JEPA:** Venkatraman et al., *"Self-Sparsifying Representations in Joint-Embedding Predictive Architectures"* (ICLR 2027, [arXiv:2612.29447](https://arxiv.org/abs/2612.29447), [`mbzuai-oryx/S2-JEPA`](https://github.com/mbzuai-oryx/S2-JEPA), Apache-2.0).
* **LP-FT:** Kumar et al., *"Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution"* (ICLR 2022, [arXiv:2202.10054](https://arxiv.org/abs/2202.10054)).

---

## License & Transparency

Licensed under the **Apache License 2.0** (see [`LICENSE`](https://github.com/hectormh88/tabjepa/blob/main/LICENSE) and [`NOTICE`](https://github.com/hectormh88/tabjepa/blob/main/NOTICE)).

> **AI-Assisted Development Note:** This library, its experimental protocol, and its verification suite were designed and developed with assistance from **Gemini 4 Neon** via **Google Antigravity**. All empirical benchmarks, numerical invariants, and unit tests were executed and verified locally on real datasets.
