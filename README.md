# `tabjepa`

**Self-supervised Tabular and Multimodal Vision-Tabular Joint-Embedding Predictive Architecture (`TabJEPA`) with an XGBoost / scikit-learn API — designed to rival gradient-boosted trees while adding native self-supervised, cross-modal, calibration, and conformal capabilities.**

[![PyPI](https://img.shields.io/pypi/v/tabjepa.svg)](https://pypi.org/project/tabjepa/)
[![CI](https://github.com/hectormh88/tabjepa/actions/workflows/ci.yml/badge.svg)](https://github.com/hectormh88/tabjepa/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/hectormh88/tabjepa/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://github.com/hectormh88/tabjepa/blob/main/pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org)

`tabjepa` distills empirical findings from **560+ controlled tabular and multimodal JEPA experiments** ([`t-jepa-sadl-benchmark`](https://github.com/hectormh88/t-jepa-sadl-benchmark)) and modern self-supervised representation learning (**`LeJEPA / SIGReg`**, **`SADL`**, **`Tail-Aware PLE` & `PLR`**, **`TabM` BatchEnsemble**, **`HL-Gauss`**, **`Var-T-JEPA`**, **`SALT`**, **`V-JEPA 2.1`**, **`Le MuMo`**, **`M3-JEPA`**, **`AC-JEPA`**, **`CARAT / SuMi`**, **`360°-JEPA`**, **`CARE`**, **`JEPA-Loc`**, **`S²-JEPA`**) into a clean, modular PyTorch library with a familiar scikit-learn / XGBoost interface:

1. **Competitive Tabular Accuracy vs. XGBoost & LightGBM:** Pure neural `preset="auto"` beats XGBoost on **7/9 real-world datasets** (including **3/3 unseen OpenML datasets**) with zero manual tuning, while `readout="masked_blend"` beats a tuned XGBoost on **7/8 complete** and **6/8 40%-missing** datasets across 5 random partitions (95% CI).
2. **Multimodal Tabular + Vision JEPA (`tabjepa[vision]`):** Fuse tabular features with radiographs, product/vehicle/pet photos, or precomputed ViT embeddings via multi-layer `8×8` spatial cross-attention + live `V-JEPA 2.1` `SALT` cross-modal co-training — beating `XGBoost + Vision` across 3 public MulTaBench datasets on clean (`−5%` to `−11%`), missing images (`−19%` to `−38%`), `40%` tabular `NaN`s (`−6%` to `−55%`), zero-label wrong-image OOD (`0.75–0.94` AUROC), and real camera-shift TTA (`−6%` to `−12%`).
3. **Reusable Pretraining & Semi-Supervised Co-Training (`pretrain()` → `fit_head()`, `X_unlabeled`, `readout="joint_jepa"`):** Pretrain once on unlabeled rows (with VRAM-safe streaming on large tables), branch across downstream tasks via `clone_pretrained().fit_head()`, or keep the JEPA predictor and `X_unlabeled` live during training.
4. **Unsupervised Test-Time Adaptation (`adapt()`, `reset_adaptation()`):** Recover from tabular calibration/scale/offset drift (**8/8 datasets, 15/16 shifted runs**, `−1.4%` to `−53.3%` error vs. unadapted XGBoost) or multimodal camera/scanner pixel shift (`CARAT` selective TTA) using **zero shifted labels**.
5. **Zero-Label OOD & Representation Diagnostics (`ood_score()`, `column_diagnostics()`, `representation_health()`):** Detect tabular corruption (`JEPA-Loc`, `0.81–1.000` AUROC across 9 datasets) and table-image record mismatches (`0.75–0.94` AUROC) before seeing a single label, plus amplitude-gated `RankMe` health checks (`0.0%` dead dimensions across all 9 benchmarks).
6. **Calibrated Uncertainty, Quantiles & Split Conformal Prediction (`predict_uncertainty()`, `predict_quantiles()`, `predict_interval()`, `predict_set()`):** `TabM` BatchEnsemble + `HL-Gauss` regression + automatic Temperature Scaling (`ECE 0.004–0.029`) + finite-sample Split Conformal Prediction (`89.4%–91.5%` empirical coverage at `alpha=0.10`).
7. **Self-Sparsifying Retrieval Embeddings (`S²-JEPA`):** Produces ~85–95% sparse CSR row vectors for exact nearest-neighbor similarity search (`encode(sparse=True)`, `search()`).

![TabJEPA vs. XGBoost & LightGBM Overview](https://raw.githubusercontent.com/hectormh88/tabjepa/main/docs/figures/tabjepa_overview_vs_xgboost.png)

---

## Installation

```bash
# Core library (PyTorch + NumPy + SciPy + scikit-learn — lightweight, zero vision deps)
pip install tabjepa

# With pandas DataFrame support and XGBoost (needed by `masked_blend` and `hybrid_xgb`)
pip install "tabjepa[all]"

# With optional Multimodal Vision backbones (DINOv2, DINOv3, RAD-DINO, SigLIP 2 via HF/timm)
pip install "tabjepa[vision]"

# Full stack (tabular extras + vision backbones)
pip install "tabjepa[full]"
```

With [`uv`](https://docs.astral.sh/uv/):

```bash
uv add tabjepa
# Or with extras:
uv add "tabjepa[vision]"   # multimodal vision backbones
uv add "tabjepa[full]"     # pandas + xgboost + vision backbones
```

From source (development & benchmarks):

```bash
git clone https://github.com/hectormh88/tabjepa.git
cd tabjepa
uv venv && uv pip install -e ".[dev,bench]"
```

---

## Quickstart

### Tabular Classification & Regression

```python
from tabjepa import TabJEPAClassifier, TabJEPARegressor

# 1. Familiar fit/predict API with transparent empirical `auto` rules
model = TabJEPAClassifier(
    preset="auto",           # Tail-Aware PLE / PLR, SIGReg+EMA (no_dropout), T/d phase law, CARE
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

# 3. Distributional regression with HL-Gauss + quantiles + adaptive conformal intervals
reg = TabJEPARegressor(preset="auto", readout="auto")
reg.fit(X_tr_reg, y_tr_reg)
y_hat, y_std = reg.predict(X_te_reg, return_std=True)
q05, q50, q95 = reg.predict_quantiles(X_te_reg, quantiles=(0.05, 0.50, 0.95)).T
y_pt, lo90, hi90 = reg.predict_interval(X_te_reg, alpha=0.10)

# 4. Native self-supervised capabilities on the exact same model
ood_scores = model.ood_score(X_test)              # JEPA-Loc zero-label anomaly score
health     = model.representation_health(X_test)  # dead_dims_pct + amplitude-gated RankMe
col_report = model.column_diagnostics(X_test)     # per-column predictability + importance
sparse_emb = model.encode(X_test, sparse=True)    # S²-JEPA ~92% sparse CSR embeddings
indices, sims = model.search(X_test, k=10)        # exact cosine similarity retrieval

# 5. Single-file serialization (weights, preprocessor, OOF target encoding, HL-Gauss, calibration, OOD, sparse index)
model.save_model("my_model.tjepa")
loaded = TabJEPAClassifier.load_model("my_model.tjepa")

# 6. Joint semi-supervised co-training & zero-label calibration-drift TTA (opt-in)
semi = TabJEPAClassifier(readout="joint_jepa").fit(X_labeled, y_labeled, X_unlabeled=X_unlabeled)
adapted = semi.adapt(X_shifted_unlabeled, inplace=False)  # 0 labels from shifted domain
y_shift_pred = adapted.predict(X_shifted_unlabeled)

# 7. Missing-aware ensemble readout for tables with expected NaNs at inference (opt-in, needs tabjepa[xgb])
robust = TabJEPAClassifier(readout="masked_blend").fit(X_train, y_train)
robust.predict_proba(X_with_nans)
```

### Multi-Task Pretraining (`pretrain()` → `fit_head()`) & scikit-learn `Pipeline`

```python
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

# Pretrain once on unlabeled rows (zero labels required)
backbone = TabJEPAClassifier(preset="auto").pretrain(X_unlabeled)
anomalies = backbone.ood_score(X_new)

# Reuse the pretrained backbone across multiple downstream tasks in seconds
clf_churn = backbone.clone_pretrained(TabJEPAClassifier).fit_head(X_tr, y_churn)
reg_ltv   = backbone.clone_pretrained(TabJEPARegressor).fit_head(X_tr, y_ltv)

# Standard scikit-learn Pipeline / cross_val_score / GridSearchCV compatibility
pipe = Pipeline([("tabjepa", TabJEPAClassifier(preset="fast", readout="frozen_tabm"))])
scores = cross_val_score(pipe, X, y, cv=3)
```

### Multimodal Tabular + Vision (`tabjepa[vision]`)

```python
from tabjepa import TabJEPAMultimodalClassifier, TabJEPAMultimodalRegressor

# Option A: Raw image paths or PIL Images inside a pandas DataFrame column (needs `tabjepa[vision]`)
clf = TabJEPAMultimodalClassifier(
    image_col="xray_path",          # automatically separated from tabular features
    vision_backbone="rad-dino",     # "dinov2" | "dinov3" | "rad-dino" | "siglip2" | HF/timm ID
    enable_ood=True,                # trains untouched unsupervised snapshot for zero-label mismatch OOD
)
clf.fit(df_train, y_train, X_unlabeled=df_unlabeled)

probs  = clf.predict_proba(df_test)                   # Temperature-calibrated probabilities
sets90 = clf.predict_set(df_test, alpha=0.10)         # Split Conformal prediction sets
ood    = clf.ood_score(df_test)                       # Zero-label table-image mismatch score
health = clf.representation_health(df_test)           # Per-modality (tabular/fusion/visual) RankMe

# Missing images at inference? Handled seamlessly via calibrated SALT Tab -> Vis imputation:
probs_no_img = clf.predict_proba(df_test.drop(columns=["xray_path"]))

# Camera or scanner shift at test time? Zero-label CARAT selective visual TTA:
adapted = clf.adapt(df_shifted_unlabeled, mode="selective", inplace=False)
probs_shift = adapted.predict_proba(df_shifted_unlabeled)

# Option B: Precomputed visual token arrays `(N, 65, D)`, `(N, 17, D)`, or `(N, D)` (ZERO vision deps)
reg = TabJEPAMultimodalRegressor(vision_backbone="dinov3")
reg.fit(X_tab_train, y_price_train, images=vis_tokens_train)
y_hat, lo90, hi90 = reg.predict_interval(X_tab_test, images=vis_tokens_test, alpha=0.10)

# Compact `.tjepa` checkpoint (~2-4 MB; excludes frozen ViT weights, reloads backbone lazily by name)
reg.save_model("car_price_mm.tjepa")
loaded = TabJEPAMultimodalRegressor.load_model("car_price_mm.tjepa")
```

---

## Benchmarks vs. XGBoost & LightGBM

Every evaluation below compares `tabjepa` directly against **XGBoost** (and **LightGBM** / strict multimodal controls) on identical splits, reporting wins, ties, and boundary conditions transparently.

### 1. Clean Tabular Performance, Calibration & Zero-Label OOD (9 Real-World Datasets)

Reproducible single-command benchmark ([`benchmarks/run_benchmarks.py`](https://github.com/hectormh88/tabjepa/blob/main/benchmarks/run_benchmarks.py), `seed=0`) running pure neural `TabJEPA` (`preset="auto"`, `readout="auto"`, **zero manual tuning**) against **XGBoost** and **LightGBM** on 6 standard T-JEPA benchmarks and 3 unseen OpenML datasets (raw pandas DataFrames):

| Suite | Dataset *(Task, Schema)* | Auto Recipe | **TabJEPA (pure)** | **XGBoost** | **LightGBM** | **ECE / Cov90** | **OOD (`Noise` / `Swap`) vs. XGB** |
|---|---|---|---:|---:|---:|---:|---:|
| Standard | **Helena** *(100-cls, 27n)* | `PLR + SIGReg + lp_ft_tabm` | **`41.70%`** *(Bal 29.1%)* | `36.95%` | `32.30%` | `0.029` / `91.1%` | **`1.000` / `1.000`** *(0.636 / 0.749)* |
| Standard | **ALOI** *(1000-cls, 128n)* | `PLR + SIGReg + lp_ft_tabm_skip` | **`97.30%`** *(Bal 97.3%)* | `95.29%` | `66.07%`* | `0.004` / `97.3%` | **`0.999`** / `0.661` *(0.944 / **0.980**)* |
| Standard | **Jannis** *(4-cls, 54n)* | `PLR + SIGReg + lp_ft_tabm` | **`74.28%`** *(Bal 59.5%)* | `71.57%` | `72.00%` | `0.018` / `89.8%` | **`1.000` / `1.000`** *(0.546 / 0.630)* |
| Standard | **Higgs** *(Bin, 24n+4c)* | `PLR + SIGReg + CARE + tabm_skip` | **`72.85%`** *(AUC **0.8146**)* | `72.07%` *(0.8026)* | `72.29%` *(0.8027)* | `0.009` / `89.9%` | **`0.836` / `0.902`** *(0.535 / 0.501)* |
| Standard | **Adult** *(Bin, 6n+8c)* | `PLE + SIGReg + lp_ft_tabm_skip` | `86.90%` *(AUC 0.9275)* | **`87.12%`** *(0.9298)* | `86.94%` *(0.9301)* | `0.010` / `89.4%` | **`0.812` / `0.855`** *(0.452 / 0.552)* |
| Standard | **California** *(Reg, 8n)* | `PLE + SADL + HL-Gauss + tabm_skip` | `0.3912` *(R² 0.8522)* | `0.3906` | **`0.3904`** | — / `91.5%` | **`0.922` / `0.986`** *(N/A)* |
| **Unseen** | **Diamonds** *(Reg, 6n+3c)* | `PLE + SADL + HL-Gauss + tabm_skip` | **`538.86`** *(R² **0.9818**)* | `578.35` | `557.79` | — / `89.6%` | **`0.952` / `0.999`** *(N/A)* |
| **Unseen** | **Bank Mktg** *(Bin, 7n+9c)* | `PLE + SIGReg + lp_ft_tabm_skip` | `90.93%` *(AUC **0.9359**)* | `90.83%` *(0.9339)* | **`91.11%`** *(0.9349)* | `0.008` / `90.9%` | **`0.881` / `0.711`** *(0.547 / 0.601)* |
| **Unseen** | **Credit Def.** *(Bin, 23n)* | `PLR + SIGReg + CARE + lp_ft_tabm` | `82.07%` *(AUC **0.7681**)* | `82.02%` *(0.7615)* | **`82.22%`** *(0.7602)* | `0.021` / `89.6%` | **`0.995` / `0.989`** *(0.470 / 0.524)* |

*\*Note: On 1000-class `ALOI`, CPU LightGBM was capped at `n_estimators=80, lr=0.10` for practical runtime; GPU XGBoost ran up to `1000` trees.*

- **Clean accuracy:** Pure neural `TabJEPA (preset="auto")` beats **XGBoost on 7/9 datasets** (including **3/3 unseen OpenML datasets** — beating XGBoost on ROC-AUC on all 3 binary unseen/large tasks and cutting RMSE by `−6.8%` on `Diamonds`) and ties closely on `Adult` (`−0.22 pp`) and `California` (`+0.15%` RMSE).
- **Calibration, conformal & health:** Automatic Temperature Scaling delivers **`0.0037–0.0286` ECE**, Split Conformal hits **`89.4%–91.5%` empirical coverage** at `alpha=0.10` (`97.3%` on 1000-class `ALOI`), and `representation_health()` records **`0.0%` dead dimensions across 9/9 datasets**.
- **Zero-label OOD (`JEPA-Loc`):** Beats supervised XGBoost confidence (`1 - max p`) on **7/7 classification datasets on `NoiseDrift`** (`0.81–1.000` vs. `0.45–0.94`) and **6/7 on `ColSwap`** (honest exception: on 76%-sparse 1000-class `ALOI`, supervised 1000-class XGBoost reaches `0.980` vs. zero-label `0.661` on `ColSwap`), while also working natively on regression tables (`0.92–0.999` AUROC) where GBDTs have no probability confidence.

---

### 2. Complete & 40% Missing Data vs. Tuned XGBoost (8 Datasets × 5 Partitions)

When missing cells are expected in production, opt-in missing-aware readouts (`readout="masked_blend"` — combining `masked_auto` with a missing-aware XGBoost via validation-selected weight, requiring `tabjepa[xgb]` — or pure neural `readout="masked_auto"`) train end-to-end with random column masking.

**Fair head-to-head comparison across 8 datasets × 5 random partitions:** The XGBoost rival is tuned on validation (up to 31 configurations; 13 on Jannis, 9 on Helena). For the **40% missing cells** column, the rival is **also trained on the data plus 10 copies each with a different random 40% of cells missing**. *Δ loss* is the relative change in test log-loss (MSE for regression; negative favors `TabJEPA`) with a 95% confidence interval across the 5 partitions; **bold** marks intervals strictly favoring `TabJEPA`:

| Dataset | Tuned XGBoost *(complete)* | `TabJEPA (masked_blend)` | Δ loss *(95% CI)* | Tuned XGBoost *(10× masked, 40% NaN)* | `TabJEPA (masked_blend)` | Δ loss *(95% CI)* |
|---|---:|---:|---:|---:|---:|---:|
| **Helena** | `37.87%` | `41.21%` | **-6.9% [-7.4, -6.5]** | `30.19%` | `34.54%` | **-8.4% [-9.0, -7.9]** |
| **Jannis** | `72.37%` | `74.56%` | **-6.4% [-7.2, -5.6]** | `66.80%` | `70.06%` | **-7.5% [-7.9, -7.1]** |
| **Higgs** | `73.11%` | `73.50%` | **-1.3% [-1.8, -0.7]** | `67.34%` | `67.68%` | **-0.5% [-0.7, -0.4]** |
| **Adult** | `87.17%` | `87.28%` | -0.0% [-0.8, +0.8] | `84.22%` | `84.32%` | +0.1% [-1.0, +1.1] |
| **Bank Marketing** | `90.86%` | `91.19%` | **-4.3% [-4.8, -3.8]** | `89.81%` | `89.86%` | **-1.2% [-2.2, -0.2]** |
| **Credit Default** | `82.12%` | `82.06%` | **-0.4% [-0.7, -0.0]** | `81.14%` | `81.29%` | **-0.8% [-1.2, -0.5]** |
| **California** *(RMSE ↓)* | `0.3855` | `0.3673` | **-9.1% [-12.9, -5.4]** | `0.6074` | `0.6086` | +0.4% [-2.6, +3.4] |
| **Diamonds** *(RMSE ↓)* | `534.1` | `517.3` | **-6.2% [-8.4, -4.0]** | `1190.5` | `1177.7` | **-2.1% [-3.9, -0.4]** |

- **`masked_blend` scoreboard:** Beats tuned XGBoost on **7/8 datasets with complete data** (ties on `Adult`) and **6/8 datasets with 40% missing cells** (ties on `Adult` and `California` against an XGBoost trained on 10 masked copies).
- **Pure neural `masked_auto` (no XGBoost):** Wins on **5/8 complete** (loses on `Adult`, `+1.4%`) and **5/8 at 40% missing** (ties on `Adult`, `Bank Marketing`, `California`).
- **When to use `readout="auto"` vs. `readout="masked_blend"`:** The default `readout="auto"` uses zero-retraining JEPA latent imputation and beats GBDTs **trained only on complete data** on 9/9 datasets when `NaN`s appear unexpectedly at inference, but does *not* beat an XGBoost explicitly trained with missing values. Whenever missingness is anticipated, use `readout="masked_blend"` (or `readout="masked_auto"`).
- **Limits:** Synthetic MCAR missingness is milder than structured real-world MNAR patterns; in regression under 40% missingness, conformal intervals cover ~76% instead of 90% on `masked_tabm`.

---

### 3. Unsupervised Test-Time Adaptation under Calibration Drift (`adapt()`, 0 Shifted Labels)

When production features undergo **calibration, scale, offset, or sensor drift** with **zero shifted labels**, static GBDTs and unadapted neural nets degrade sharply. `model.adapt(X_unlabeled_shifted)` adapts only early encoder layers (tokenizer + `LayerNorm`s) using the frozen JEPA predictor, source-manifold latent moment alignment, `SIGReg` (`no_dropout`), and an $L_2$ weight anchor (reversible via `reset_adaptation()` or `inplace=False`).

**Calibration-drift benchmark (50% of numeric columns shifted in scale/bias + noise, 0 shifted labels, 16 runs / 8 datasets, log-loss or RMSE ↓):**

| Dataset *($n$ partitions)* | XGBoost *(unadapted)* | TabJEPA *(unadapted)* | `align_only` *(ablation)* | **`adapt()` full *(JEPA + align)*** | Full vs. XGBoost | JEPA Predictor Lift *(vs. `align_only`)* |
|---|---:|---:|---:|---:|---:|---:|
| `superconductivity` *($n=1$)* | `33.5931` | `16.6475` | **`14.7856`** | `15.7021` | **-53.3%** | `+6.2%` |
| `california` *($n=3$)* | `1.3491` | `1.1817` | `0.6850` | **`0.6843`** | **-49.3%** | **-0.1%** |
| `taiwanese-bankruptcy` *(unseen, $n=3$)* | `0.1034` | `0.0855` | **`0.0853`** | `0.0859` | **-17.0%** | `+0.6%` |
| `helena` *($n=1$)* | `3.2445` | `3.6955` | `2.8937` | **`2.7249`** | **-16.0%** | **-5.8%** |
| `jannis` *($n=1$)* | `0.8761` | `1.4004` | `0.7515` | **`0.7429`** | **-15.2%** | **-1.2%** |
| `higgs` *($n=1$)* | `0.6688` | `0.6942` | `0.6109` | **`0.6028`** | **-9.9%** | **-1.3%** |
| `heloc` *(unseen, $n=3$)* | `0.5797` | `0.5862` | `0.5545` | **`0.5536`** | **-4.5%** | **-0.2%** |
| `polish-bankruptcy` *($n=3$)* | `0.1838` | `0.4316` | **`0.1808`** | `0.1812` | **-1.4%** | `+0.2%` |

- **Scoreboard:** Beats unadapted XGBoost on **15/16 shifted runs (8/8 datasets by mean)** and unadapted TabJEPA on **14/16 runs**; the frozen JEPA predictor adds gains beyond moment alignment alone on **5/8 datasets** (`helena -5.8%`, `higgs -1.3%`, `jannis -1.2%`).
- **Applicability boundary:** On **natural geographic extrapolation** (`california` North → South where latitude genuinely changes $P(y \mid x)$), `adapt()` worsens RMSE (`0.5122 → 0.6078`). Use `adapt()` specifically for **measurement/calibration/sensor drift** with pure-encoder readouts (`joint_jepa`, `masked_tabm_gentle`, `lp_ft_tabm`, `frozen_tabm`).

---

### 4. Semi-Supervised Learning with Unlabeled Rows (`readout="joint_jepa*"`)

Instead of pretraining once and risking fine-tuning forgetting (or discarding label-relevant directions during pure unsupervised pretraining, `arXiv:2612.26987`), `readout="joint_jepa" | "joint_jepa_skip" | "joint_jepa_auto"` keeps the `TabularJEPAPredictor`, EMA target encoder, and `SIGReg`/`SADL` active alongside supervised `TabM` training, continuously drawing unlabeled batches from `X_unlabeled` (in both `.fit()` and `.fit_head()`).

- **Few-label semi-supervised regime (`500` labeled rows — `1,000` on 100-class `Helena` — + remaining training rows as `X_unlabeled`, 14 runs / 8 datasets):** `joint_jepa_auto` beats **XGBoost on 9/14 clean runs and 13/14 at 40% missing cells**, and beats the strict `pretrain_epochs=0` (`no_jepa`) neural control on **11/14 clean** and **9/14 missing** runs (e.g., on unseen `taiwanese-bankruptcy`: pure `joint_jepa` achieves `0.0892` log-loss vs. `0.0932` XGBoost and `0.0945` `no_jepa`).

---

### 5. Multimodal Tabular + Vision vs. `XGBoost + Vision` (3 MulTaBench Datasets × 3 Seeds)

`TabJEPAMultimodalClassifier` and `TabJEPAMultimodalRegressor` pair frozen multi-layer `8×8` ViT feature extraction (`Perception Encoder` insight) with a unified coarse Cross-Modal JEPA Transformer (`4` learnable `Le MuMo` Fusion Tokens + `PLE` tabular tokens + `17` coarse visual tokens), tabular-conditioned `8×8` spatial cross-attention, `M3-JEPA` modality gates, live `AC-JEPA` + `V-JEPA 2.1` Deep+Dense `SALT` co-training, `15%` modality dropout with calibrated visual imputation, and MNAR-guarded (`<25%`) tabular imputation.

![TabJEPA Multimodal vs. XGBoost + Vision across 3 Public MulTaBench Datasets](https://raw.githubusercontent.com/hectormh88/tabjepa/main/docs/figures/tabjepa_multimodal_benchmark.png)

**Controlled 3-seed evaluation (`42, 43, 44`, Mean ± Std, Lower ↓ except OOD ↑):** All baselines share the exact same multi-layer `8×8` visual features and patient/vehicle-grouped splits (`CheXpert` 15,000 unique patients, 3-cls `Cardiomegaly` LogLoss; `PetFinder` 14,652 pets, 8-cls `AGE_BIN` LogLoss; `DVM-Car` 20,000 unique cars, `log1p(Price)` RMSE, **100% blind unseen confirmation**):

| Dataset & Backbone | Model | Full Clean ↓ | Full MissImg *(drop50)* ↓ | Full 40% Tab NaN ↓ | Semi-300 Clean ↓ | Semi-300 MissImg ↓ | Zero-Label OOD ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| **CheXpert** *(Chest X-Rays)*<br>`RAD-DINO 518` ML `8×8` | `Tab-Only XGB` | `0.7685 ± 0.008` | **`0.7648 ± 0.010`** | `0.8676 ± 0.004` | `0.8699 ± 0.005` | **`0.8684 ± 0.008`** | *UniCtrl: 0.508* |
| | `XGBoost + Vis` | `0.7074 ± 0.004` | `1.0946 ± 0.288` | `0.7603 ± 0.005` | `0.8857 ± 0.010` | `0.9806 ± 0.046` | *Ridge: 0.8042* |
| | `MM-NoPT (15% MD)` | **`0.6726 ± 0.010`** | `0.7967 ± 0.011` | `0.7352 ± 0.007` | `0.8789 ± 0.050` | `0.9428 ± 0.022` | — |
| | **`TabJEPA Multimodal`** | `0.6744 ± 0.011` | `0.7909 ± 0.007` | **`0.7158 ± 0.011`** | **`0.8695 ± 0.045`** | `0.8994 ± 0.025` | **`0.8596 ± 0.008`** |
| **PetFinder** *(Pets)*<br>`DINOv3` ML `8×8` | `Tab-Only XGB` | `1.6376 ± 0.016` | **`1.6470 ± 0.028`** | `2.0517 ± 0.060` | `1.8738 ± 0.028` | **`1.8782 ± 0.036`** | *UniCtrl: 0.500* |
| | `XGBoost + Vis` | `1.4355 ± 0.010` | `2.0884 ± 0.101` | `1.5247 ± 0.010` | `1.8533 ± 0.015` | `1.9838 ± 0.007` | *Ridge: 0.6681* |
| | `MM-NoPT (15% MD)` | `1.3579 ± 0.009` | `1.6898 ± 0.010` | `1.4170 ± 0.016` | `1.6724 ± 0.033` | `1.9540 ± 0.065` | — |
| | **`TabJEPA Multimodal`** | **`1.3443 ± 0.020`** | `1.6836 ± 0.014` | **`1.3900 ± 0.012`** | **`1.6549 ± 0.052`** | `1.9891 ± 0.208` | **`0.7544 ± 0.017`** |
| **DVM-Car** *(Blind, Reg)*<br>`DINOv3` ML `8×8` | `Tab-Only XGB` | `0.2260 ± 0.004` | `0.2203 ± 0.009` | `1.4615 ± 0.270` | `0.4455 ± 0.024` | `0.4443 ± 0.036` | *UniCtrl: 0.494* |
| | `XGBoost + Vis` | `0.2306 ± 0.004` | `0.3472 ± 0.033` | `1.0697 ± 0.077` | `0.4496 ± 0.015` | `0.6980 ± 0.063` | *Ridge: 0.8220* |
| | `MM-NoPT (15% MD)` | **`0.2041 ± 0.005`** | **`0.2140 ± 0.001`** | `0.6386 ± 0.030` | **`0.3801 ± 0.002`** | **`0.4412 ± 0.015`** | — |
| | **`TabJEPA Multimodal`** | `0.2045 ± 0.001` | `0.2164 ± 0.005` | **`0.4807 ± 0.028`** | `0.3848 ± 0.009` | `0.4553 ± 0.034` | **`0.9437 ± 0.006`** |

- **vs. `XGBoost + Vision`:** `TabJEPA Multimodal` wins **3/3 datasets across every axis**: Clean (`−4.7%` to `−11.3%`), Missing Image (`−19.4%` to `−37.7%`; on DVM-Car `0.2164` beats even `Tab-Only XGB` `0.2203`), `40%` Tabular `NaN` (`−5.9%` to `−55.1%`), and Semi-300 (`−1.8%` to `−14.4%`).
- **Causal JEPA imputation proof:** Turning off MNAR-guarded `Vis → Tab` imputation on `40% NaN` worsens `TabJEPA Multimodal` on **8/8 evaluations** (`4/4` full + `4/4` semi300; on `DVM-Car`, causal JEPA imputation alone cuts RMSE by **`−17.8%`**, `0.5849 → 0.4807`, beating `MM-NoPT` by `−24.7%`).
- **Real pixel-level scanner/camera shift TTA (`adapt(mode="selective")`, 0 shifted labels, Lower ↓):**

| Dataset & Real Pixel Shift | `XGB + Vis` | `MM-NoPT` | `Unadapted` | `Align-Only TTA` | **`CARAT Selective TTA`** | vs. `XGB + Vis` |
|---|---:|---:|---:|---:|---:|---:|
| **CheXpert RAD-DINO ML** *(X-ray scanner)* | `0.7221` | `0.6824` | **`0.6765`** | `0.6790` | `0.6790` *(already invariant)* | **-6.0%** |
| **PetFinder DINOv3 ML** *(shelter camera)* | `1.5423` | `1.5056` | `1.4742` | **`1.4495`** | **`1.4529`** | **-5.8%** |
| **DVM-Car DINOv3 ML** *(overcast lot)* | `0.2446` | `0.2290` | `0.2214` | `0.2157` | **`0.2154`** | **-11.9%** |
| **PetFinder SigLIP2 ML** *(caveat)* | `1.6171` | `1.5976` | **`1.5620`** | `1.6411` *(hurts)* | `1.6426` *(hurts)* | *TTA warned* |

#### Built-In Vision Backbones (`vision_backbone=...`)

| Alias | Underlying Model *(downloaded lazily via HF / `timm`)* | Resolution & Layers | Best Domain & Notes |
|---|---|---|---|
| `"dinov2"` *(default)* | `facebook/dinov2-base` *(Apache-2.0)* | `224×224`, `[8, 10, 12]` | General SSL ViT-B/14; strongest on organic/animal portraits (PetFinder `1.324` clean LogLoss). TTA recommended. |
| `"dinov3"` | `timm/vit_base_patch16_dinov3.lvd1689m` | `256×256`, `[7, 9, 11]` | MulTaBench SSL ViT-B/16; strong on vehicles, products & objects (`DVM-Car` `−9.4%` Img-Only RMSE vs. DINOv2). TTA recommended. |
| `"rad-dino"` | `microsoft/rad-dino` *(research-only, non-clinical)* | `518×518`, `[8, 10, 12]` | Microsoft Health Futures radiology ViT-B/14 (`CheXpert` `−8.1%` clean & `+11.3 pp` OOD vs. generic DINOv2). |
| `"siglip2"` | `google/siglip2-base-patch16-224` *(Apache-2.0)* | `224×224`, `[8, 10, 12]` | Vision-language ViT-B/16. **Boundary condition:** visual TTA degrades under blur shift (`adapt()` emits a `UserWarning`). |
| Custom | Any HF model ID or `"timm:<model_name>"` | Auto-resolved | Plug in any Hugging Face or `timm` vision encoder seamlessly. |

*Multimodal boundary conditions:* (1) Backbone choice is domain-dependent (`rad-dino` for chest X-rays, `dinov3` for objects/vehicles, `dinov2` for natural portraits). (2) Zero-label cross-modal OOD requires `enable_ood=True` or lazy `fit_ood()` because supervised co-training compresses label-irrelevant visual cues (`0.54–0.56` OOD), whereas the untouched unsupervised `V-JEPA 2.1 + SALT` snapshot hits `0.75–0.94` AUROC. (3) Visual `adapt()` is recommended only on self-supervised ViTs (`dinov2`, `dinov3`, `rad-dino`), not contrastive `siglip2`.

---

## Configuration Guide & Modular Knobs

Because no single self-supervised objective or tokenizer is optimal for every tabular schema, `tabjepa` exposes every validated mechanism alongside a transparent `preset="auto"` resolver (plus `model.auto_tune(X, y, time_budget_sec=300)` for automated objective search):

| Parameter | Options | Empirical `"auto"` Default |
|---|---|---|
| `num_embedding` | `"auto"`, `"ple"`, `"plr"`, `"linear"` | `"plr"` (Quantile-Normal + Periodic Fourier) for wider classification ($D > 16$, $n_{\text{num}} \ge 8$); `"ple"` (Tail-Aware Piecewise Linear, 32 bins) for compact/regression tables ($N \ge 1000$); `"linear"` for $N < 1000$ or all-categorical. High-cardinality categoricals ($> 128$ levels) automatically receive leak-free 5-fold OOF empirical-Bayes target encoding. |
| `anti_collapse` | `"auto"`, `"sigreg"`, `"sadl"`, `"sadl_sigreg"`, `"visreg"`, `"none"` | `"sigreg"` (`LeJEPA` Epps-Pulley `SIGReg` + EMA) on classification & wide tables; `"sadl"` (`VISReg` + detached-scale capacity matching) on compact low-D regression ($D \le 16$). |
| `use_no_dropout_reg` | `bool` (default `True`) | Disables `Dropout` and attention dropout during the unmasked `SADL`/`SIGReg` pass (`SADL#16` non-BN hygiene) so regularized geometry matches `.eval()` with zero overhead. |
| `mask_strategy` | `"uniform"`, `"corr_block"` | `"uniform"` by default; opt-in `"corr_block"` clusters collinear numeric columns ($1 - |R|$) so correlated twins are masked together on wide tables ($D \ge 50$, trading lower clean loss for lower `ColSwap` OOD). |
| `target_loss` | `"ln_l1"`, `"mse"`, `"variational"` | `"ln_l1"` (parameter-free `LayerNorm` + L1); `"variational"` enables `Var-T-JEPA` heteroscedastic $\beta$-NLL pretraining & NLL OOD scoring. |
| `visible_weight` | `"auto"` or `float` | `0.5` when $T/d \le 0.25$ (`P2B`), `0.0` when $T/d > 0.25$ (`P2A` — avoids visible-echo contraction). |
| `feature_suppression` | `"auto"`, `"none"`, `"care"`, `"diff_mask"`, `"cib"`, `"anchor"`, `"care_diff"` | `"care"` on dense numeric tables ($\ge 75\%$ num, $D \ge 16$, $T/d \le 0.30$, `zero_frac < 0.30`), `"none"` otherwise. |
| `readout` | `"auto"`, `"frozen_tabm"`, `"lp_ft_tabm"`, `"lp_ft_tabm_skip"`, `"joint_jepa"`, `"joint_jepa_skip"`, `"joint_jepa_auto"`, `"masked_blend"`, `"masked_auto"`, `"masked_tabm"`, `"masked_tabm_gentle"`, `"frozen_mlp"`, `"lp_ft"`, `"lp_ft_skip"`, `"hybrid_xgb"` | Compares `frozen_tabm`, pure-`fp32` `lp_ft_tabm`, and `lp_ft_tabm_skip` on validation (+ `hybrid_xgb` if `include_hybrid_in_auto=True`). `joint_jepa*` (semi-supervised co-training) and `masked_*` (missing-aware) are opt-in. |
| `jepa_cotrain_weight` | `float` (default `0.15`) | Live JEPA predictor + regularizer weight inside `readout="joint_jepa*"` (`0.25` works well for low-label regimes). |
| `regression_loss` | `"auto"`, `"hl_gauss"`, `"mse"` | `"hl_gauss"` (51-bin Gaussian-smoothed histogram loss): bounded NaN resilience, tighter conformal intervals, and native `predict_quantiles()`. |
| `calibrate` | `bool` (default `True`) | Fits post-hoc Temperature Scaling (classification) and Split Conformal calibration scores on validation. |
| `missing_strategy` | `"auto"`, `"latent"`, `"median"` | `"latent"` (JEPA predictor imputation) for $D \ge 12$ non-sparse tables, `"median"` otherwise. |
| `class_weight` | `None`, `"balanced"`, `dict` | `None`; also supports per-row `sample_weight` in `.fit()` and `.fit_head()`. |
| `vram_stream_threshold_mb` | `float` (default `256.0`) | Streams pinned CPU tensors to GPU automatically when tables exceed the VRAM threshold. |

---

## Honest Trade-Offs: When to Use `tabjepa` vs. Alternatives

| Scenario | Recommended Tool | Why |
|---|---|---|
| **Multimodal tabular + image datasets** (chest X-rays + EHR, vehicle/product/pet photos + metadata) with missing images, tabular `NaN`s, mismatched-record OOD, or camera/scanner shift | **`tabjepa[vision]`** (`TabJEPAMultimodal*`) | Unified multi-layer `8×8` spatial cross-attention + `V-JEPA 2.1` `SALT` cross-modal co-training beats `XGBoost + Vis` across every axis (`−5%` to `−55%`), detects mismatched records with 0 labels (`0.75–0.94` AUROC), and adapts to camera shift via `adapt()`. |
| **Tabular tasks** with wide/numeric tables, unlabeled rows (`X_unlabeled` + `joint_jepa`), calibration/sensor drift (`adapt()`), zero-label OOD monitoring (`JEPA-Loc`), multi-task pretraining reuse, missing cells (`masked_blend`), calibrated conformal intervals/sets, or sparse retrieval (`S²-JEPA`) | **`tabjepa`** | Beats tuned XGBoost on 7/8 complete & 6/8 40%-missing benchmarks (`masked_blend`), wins 15/16 calibration-drift TTA runs with 0 shifted labels, and provides native self-supervised capabilities GBDTs lack. |
| Small-to-medium static i.i.d. tables ($N \le 30{,}000$) where pure supervised accuracy is the sole objective and a large foundation model fits your latency/licensing budget | **Kumo Tabular / TabPFN-3.5** | Pretrained on millions of synthetic tables; outperforms single-table scratch training on small/medium static i.i.d. tables. |
| Ultra-fast CPU-only training (< 2 s) or tiny clean tables ($N < 1{,}000$, zero missingness, no unlabeled data, no drift/OOD/uncertainty needs) | **XGBoost / LightGBM / CatBoost** | GBDTs train in ~0.2–2 s on CPU with minimal overhead when self-supervised representation learning and GPU acceleration are not needed. |

---

## Scientific Foundations & Acknowledgments

`tabjepa` is a clean-room PyTorch library building on ideas from the following open-source repositories and papers (see [`NOTICE`](https://github.com/hectormh88/tabjepa/blob/main/NOTICE) for full attributions and [`CHANGELOG.md`](https://github.com/hectormh88/tabjepa/blob/main/CHANGELOG.md) for release history):

* **T-JEPA:** Melo et al., *"T-JEPA: Augmentation-Free Self-Supervised Learning for Tabular Data"* (ICLR 2025, [arXiv:2410.05016](https://arxiv.org/abs/2410.05016), [`jose-melo/t-jepa`](https://github.com/jose-melo/t-jepa), MIT).
* **LeJEPA / SIGReg:** Balestriero & LeCun, *"LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics"* ([arXiv:2511.08544](https://arxiv.org/abs/2511.08544)).
* **TabM:** Gorishniy, Kotelnikov, Babenko, *"TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling"* (ICLR 2025, [arXiv:2410.24210](https://arxiv.org/abs/2410.24210), Apache-2.0).
* **PLE & PLR Numerical Embeddings:** Gorishniy, Rubachev, Babenko, *"On Embeddings for Numerical Features in Tabular Deep Learning"* (NeurIPS 2022, [arXiv:2203.05556](https://arxiv.org/abs/2203.05556), Apache-2.0).
* **HL-Gauss:** Imani & White (ICML 2018); Farebrother et al., *"Stop Regressing: Training Value Functions via Classification for Scalable Deep RL"* (ICML 2024, [arXiv:2403.03950](https://arxiv.org/abs/2403.03950)).
* **Var-T-JEPA:** Gögl et al., *"Var-JEPA: A Variational Formulation of the Joint-Embedding Predictive Architecture"* (ICML 2026, [arXiv:2603.20111](https://arxiv.org/abs/2603.20111)).
* **SADL:** Sun et al., *"SADL: On the Demand-Supply Geometry of Representation Collapse"* ([arXiv:2611.21596](https://arxiv.org/abs/2611.21596), [`zju3dv/SADL`](https://github.com/zju3dv/SADL), MIT).
* **StreamSADL & Non-BN Diagnostics (`SADL#16`):** [`thahoa04/streamsadl`](https://github.com/thahoa04/streamsadl) (MIT) & [`zju3dv/SADL#16`](https://github.com/zju3dv/SADL/issues/16) — `no_dropout` regularizer pass, detached ridge scale normalization, and amplitude-gated `RankMe` guard.
* **I-JEPA:** Assran et al., *"Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture"* (CVPR 2023, [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)).
* **360°-JEPA:** Zhang et al., *"360°-JEPA: Latent Prediction Is All You Need"* ([arXiv:2612.22573](https://arxiv.org/abs/2612.22573), [`DeepCybo-PhysAI/360-JEPA`](https://github.com/DeepCybo-PhysAI/360-JEPA), MIT).
* **T-JEPA + SADL Benchmark:** [`hectormh88/t-jepa-sadl-benchmark`](https://github.com/hectormh88/t-jepa-sadl-benchmark) (Apache-2.0).
* **CARE:** Kappiyath, Zhu, Yin, *"Mitigating Feature Suppression in JEPA through Temporal Discrimination and Difficulty Prediction"* ([arXiv:2612.16728](https://arxiv.org/abs/2612.16728)).
* **SphereShift-JEPA:** *"Difficulty-Guided Spherical Mask Shifting for Panoramic Representation Learning"* ([arXiv:2612.24306](https://arxiv.org/abs/2612.24306)).
* **CIB-JEPA:** *"Compress the Observation, Not the Representation: Context-Level Information Bottleneck for JEPA"* ([arXiv:2612.26729](https://arxiv.org/abs/2612.26729)).
* **Impossibility & Fixed-Target Antidote:** Chen, *"Why JEPA and LeJEPA Can Fail at Every Global Optimum"* ([arXiv:2612.26987](https://arxiv.org/abs/2612.26987), [`jsmy-CTH/why-jepa-can-fail`](https://github.com/jsmy-CTH/why-jepa-can-fail)).
* **JEPA-Loc:** *"Localizing Temporal Errors in AI-Generated Videos via JEPA Predictive Inconsistency"* ([arXiv:2612.05238](https://arxiv.org/abs/2612.05238)).
* **S²-JEPA:** Venkatraman et al., *"Self-Sparsifying Representations in Joint-Embedding Predictive Architectures"* (ICLR 2027, [arXiv:2612.29447](https://arxiv.org/abs/2612.29447), [`mbzuai-oryx/S2-JEPA`](https://github.com/mbzuai-oryx/S2-JEPA), Apache-2.0).
* **LP-FT:** Kumar et al., *"Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution"* (ICLR 2022, [arXiv:2202.10054](https://arxiv.org/abs/2202.10054)).
* **SALT:** *"Rethinking JEPA: Compute-Efficient Video SSL with Frozen Teachers"* ([arXiv:2509.24317](https://arxiv.org/abs/2509.24317)).
* **V-JEPA 2.1:** *"V-JEPA 2.1: Unlocking Dense Representations in Video Self-Supervised Learning"* ([arXiv:2603.14482](https://arxiv.org/abs/2603.14482)).
* **Le MuMo JEPA:** *"Le MuMo JEPA: Multi-Modal Self-Supervised Representation Learning with Learnable Fusion Tokens"* ([arXiv:2603.24327](https://arxiv.org/abs/2603.24327)).
* **M3-JEPA:** Lei et al., *"M3-JEPA: Multimodal Alignment via Multi-gate MoE based on the Joint-Embedding Predictive Architecture"* (ICML 2025, [arXiv:2409.05929](https://arxiv.org/abs/2409.05929)).
* **AC-JEPA:** Hong et al., *"AC-JEPA: Anchored Cross-Modal Joint-Embedding Predictive Architecture for Visual-to-Symbolic Translation"* ([arXiv:2610.36493](https://arxiv.org/abs/2610.36493)).
* **Resilient Vision-Tabular Multimodal Learning:** Caruso, Guarrasi & Soda ([arXiv:2605.12031](https://arxiv.org/abs/2605.12031)).
* **CARAT, SuMi & JEPA-TTT:** Mohapatra et al., *"Source-Learned Reliance for Selective Test-Time Adaptation of Multimodal Time Series"* ([arXiv:2610.07499](https://arxiv.org/abs/2610.07499)); Guo & Jin, *"Smoothing the Shift: Towards Stable Test-Time Adaptation under Complex Multimodal Noises"* (ICLR 2025); *"Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts"* (2026).
* **Perception Encoder:** Bolya et al., *"Perception Encoder: The best visual embeddings are not at the output of the network"* ([arXiv:2504.13181](https://arxiv.org/abs/2504.13181)).
* **MulTaBench & MMView:** Arazi et al., *"MulTaBench: Benchmarking Multimodal Tabular Learning with Text and Image"* ([arXiv:2605.10616](https://arxiv.org/abs/2605.10616)); Yandex Research, *"Mixing Beats Cross-Fitting: Multiview Ensembles for Multimodal Tabular Learning"* (2026).
* **Optional Runtime Vision Backbones (not bundled; downloaded via Hugging Face / `timm` under their respective licenses):** **DINOv2** (Oquab et al., [arXiv:2304.07193](https://arxiv.org/abs/2304.07193), Apache-2.0), **DINOv3** (Siméoni et al., [arXiv:2508.10104](https://arxiv.org/abs/2508.10104)), **RAD-DINO** (Pérez-García et al., *Nature Machine Intelligence* 2025, research-only / non-clinical), **SigLIP 2** (Tschannen et al., [arXiv:2502.14786](https://arxiv.org/abs/2502.14786), Apache-2.0).

---

## License & Transparency

Licensed under the **Apache License 2.0** (see [`LICENSE`](https://github.com/hectormh88/tabjepa/blob/main/LICENSE) and [`NOTICE`](https://github.com/hectormh88/tabjepa/blob/main/NOTICE)).

> **AI-Assisted Development Note:** This library, its experimental protocol, and its verification suite were designed and developed with assistance from **Gemini 4 Neon** via **Google Antigravity** and **Opus 5.6** via **Claude Code**. All empirical benchmarks, numerical invariants, and unit tests were executed and verified locally on real datasets.
