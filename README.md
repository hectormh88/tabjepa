# `tabjepa`

**Self-supervised Tabular Joint-Embedding Predictive Architecture (`T-JEPA + SADL`) with an XGBoost / scikit-learn API — plus native capabilities gradient-boosted trees cannot offer.**

[![PyPI](https://img.shields.io/pypi/v/tabjepa.svg)](https://pypi.org/project/tabjepa/)
[![CI](https://github.com/hectormh88/tabjepa/actions/workflows/ci.yml/badge.svg)](https://github.com/hectormh88/tabjepa/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/hectormh88/tabjepa/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://github.com/hectormh88/tabjepa/blob/main/pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org)

`tabjepa` distills empirical laws discovered across **255+ controlled tabular JEPA experiments** ([`t-jepa-sadl-benchmark`](https://github.com/hectormh88/t-jepa-sadl-benchmark)) and late-2026 JEPA research (`SADL`, `360°-JEPA`, `CARE`, `SphereShift-JEPA`, `CIB-JEPA`, `JEPA-Loc`, `S²-JEPA`) into a clean, modular PyTorch library designed to **rival XGBoost & LightGBM in accuracy while adding native self-supervised superpowers**:

1. **Reusable semi-supervised pretraining (`pretrain()` → `fit_head()` & `X_unlabeled`):** Pretrain once on unlabeled rows (even with VRAM-safe streaming on large tables), then attach multiple downstream classification or regression heads in seconds via `clone_pretrained().fit_head()`.
2. **Native missing-value latent imputation:** When features drop out unexpectedly at inference (`NaN`), the pretrained JEPA predictor imputes missing column latents directly without retraining — outperforming `XGBoost-NaN` on **8/9 real datasets** (`+42.5 pp` on Bank Marketing, `+36.7 pp` on Adult, `+11.6 pp` on Credit Default, `2.86×` lower RMSE on Diamonds).
3. **Zero-label OOD & structural column diagnostics (`ood_score()`, `column_diagnostics()`):** Uses `JEPA-Loc` latent predictive inconsistency to flag covariate shift and cross-column corruption (`0.858` vs. `0.552` XGBoost on Adult `ColSwap`) and score per-column structural predictability before seeing a single label.
4. **Self-sparsifying embeddings & similarity search (`S²-JEPA`):** Produces ~90–95% sparse CSR row vectors for exact nearest-neighbor retrieval, lookalike search, and tabular RAG.

![TabJEPA 9-Dataset Benchmark vs. XGBoost & LightGBM](https://raw.githubusercontent.com/hectormh88/tabjepa/main/docs/figures/tabjepa_benchmark_9datasets.png)

---

## Installation

```bash
# Core library (PyTorch + NumPy + SciPy + scikit-learn)
pip install tabjepa

# With pandas DataFrame support and optional Hybrid JEPA-Boost (XGBoost) readout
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
    preset="auto",           # applies T/d phase law, SADL, target LN+L1, CARE, TF32 parity
    readout="auto",          # compares Frozen MLP, fp32 LP-FT, and LP-FT+RawSkip on val
    class_weight="balanced", # optional class balancing & sample_weight support
)

# Accepts pandas DataFrames or NumPy arrays, mixed num/cat columns, NaNs, and X_unlabeled:
model.fit(X_train, y_train, X_unlabeled=X_unlabeled, eval_set=(X_val, y_val))
print(model.explain_config())

# 2. Standard predictions + native feature importances (scikit-learn compatible)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)
importances = model.feature_importances_   # shape (D,), sums to 1.0

# 3. Native JEPA superpowers on the exact same model
ood_scores = model.ood_score(X_test)                   # JEPA-Loc zero-label anomaly score
col_report = model.column_diagnostics(X_test)          # per-column predictability + importance
sparse_emb = model.encode(X_test, sparse=True)         # S²-JEPA ~92% sparse embeddings
indices, sims = model.search(X_test, k=10)             # exact cosine similarity retrieval

# 4. Single-file serialization (weights, preprocessor, importances, OOD, sparse index, TF32 parity)
model.save_model("my_model.tjepa")
loaded = TabJEPAClassifier.load_model("my_model.tjepa")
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
pipe = Pipeline([("tabjepa", TabJEPAClassifier(preset="fast", readout="frozen_mlp"))])
scores = cross_val_score(pipe, X, y, cv=3)
```

---

## Modular Knobs & Empirical `auto` Rules

Because no single self-supervised objective is universally optimal across every tabular regime (compact vs. high-dimensional, dense vs. sparse, numeric vs. mixed), `tabjepa` exposes every validated mechanism as a clean parameter alongside a transparent `preset="auto"` resolver:

| Parameter | Options | Empirical `"auto"` Default |
|---|---|---|
| `anti_collapse` | `"sadl"`, `"visreg"`, `"none"` | `"sadl"` (`VISReg(eps=1e-12)` + `CanonicalCapacityMatching`, eliminating non-BN Transformer collapse). |
| `target_loss` | `"ln_l1"`, `"mse"` | `"ln_l1"` (parameter-free `F.layer_norm` + L1; variance reduction & sparse rescue). |
| `visible_weight` | `"auto"` or `float` | `0.5` when $T/d \le 0.25$ (`P2B`), `0.0` when $T/d > 0.25$ (`P2A` — avoids visible-echo contraction). |
| `feature_suppression` | `"auto"`, `"none"`, `"care"`, `"diff_mask"`, `"cib"`, `"anchor"`, `"care_diff"` | `"care"` on predominantly numeric dense tables ($\ge 75\%$ num, $D \ge 16$, $T/d \le 0.30$), `"none"` otherwise. |
| `readout` | `"auto"`, `"frozen_mlp"`, `"lp_ft"`, `"lp_ft_skip"`, `"hybrid_xgb"` | Selects best among `frozen_mlp`, pure-`fp32` `lp_ft`, and `lp_ft_skip` (plus `hybrid_xgb` if `include_hybrid_in_auto=True`) on validation. |
| `missing_strategy` | `"auto"`, `"latent"`, `"median"` | `"latent"` (in-distribution JEPA predictor imputation) for $D \ge 12$ non-sparse tables, `"median"` otherwise. |
| `class_weight` | `None`, `"balanced"`, `dict` | `None`; also supports per-row `sample_weight` in `.fit()` and `.fit_head()`. |
| `encoder_size` | `"auto"`, `"tiny"`, `"base"` | `"tiny"` (`~67K` params) for small tables or `preset="fast"`; `"base"` (`~1.8M`) otherwise. |
| `vram_stream_threshold_mb` | `float` (default `256.0`) | Streams pinned CPU tensors to GPU automatically when tables exceed the VRAM threshold. |

Need automated search over pretraining objectives as well? Use `model.auto_tune(X, y, time_budget_sec=300)` to benchmark `none`, `care`, `diff_mask`, and `cib` on validation and keep the winner.

---

## Live Benchmark Results — 9 Real-World Datasets (6 Standard + 3 Unseen OpenML)

All numbers below were produced directly by running `tabjepa` v0.1.0 (`preset="auto"`, `readout="auto"`, **zero manual hyperparameter tuning**) against XGBoost and LightGBM on identical train/val/test splits (`seed=0`, see [`benchmarks/run_benchmarks.py`](https://github.com/hectormh88/tabjepa/blob/main/benchmarks/run_benchmarks.py)):

| Suite | Dataset (Task, Schema) | `auto` Recipe | **TabJEPA (pure)** | **TabJEPA Hybrid** *(+`fit_head`)* | **XGBoost** | **LightGBM** | **40% Missing (`TabJEPA` vs. `XGB-NaN`)** |
|---|---|---|---:|---:|---:|---:|---:|
| Standard | **Helena** *(100-cls, 27 num)* | `P2B + CARE + lp_ft` | **`38.62%`** | `36.95%` | `36.98%` | `31.99%` | **`12.22%`** vs. `11.12%` *(+1.1 pp)* |
| Standard | **ALOI** *(1000-cls, 128 num)* | `P2A + lp_ft_skip` | **`96.67%`** | `92.26%` | `95.29%` | `66.07%`* | **`28.86%`** vs. `22.57%` *(+6.3 pp)* |
| Standard | **Higgs** *(Binary, 24n+4c)* | `P2B + CARE + lp_ft` | **`72.55%`** *(AUC 0.8036)* | `72.49%` | `72.07%` *(0.8026)* | `72.29%` *(0.8027)* | **`61.23%`** vs. `54.06%` *(+7.2 pp)* |
| Standard | **Jannis** *(4-cls, 54 num)* | `P2A + lp_ft` | `71.50%` *(BalAcc **55.7%**)* | `71.63%` | `71.77%` *(55.2%)* | **`71.85%`** *(55.4%)* | **`54.79%`** vs. `45.32%` *(+9.5 pp)* |
| Standard | **Adult** *(Binary, 6n+8c)* | `P2B + lp_ft` | `85.71%` | `87.06%` | **`87.12%`** | `86.94%` | **`81.84%`** vs. `45.14%` *(+36.7 pp)* |
| Standard | **California** *(Reg., 8 num)* | `P2B + frozen_mlp` | `0.4400` *(R² 0.813)* | `0.3941` *(R² 0.850)* | `0.3906` | **`0.3904`** | `2.538` vs. **`1.409`** *(RMSE ↓)* |
| **Unseen** | **Credit Default** *(23 num, OpenML 42477)* | `P2B + CARE + lp_ft` | **`82.44%`** *(BalAcc **66.0%**)* | `82.11%` *(AUC **0.7620**)* | `82.02%` *(0.7615)* | `82.22%` *(0.7602)* | **`80.38%`** vs. `68.76%` *(+11.6 pp)* |
| **Unseen** | **Diamonds** *(Reg., 6n+3c, OpenML 42225)* | `P2B + frozen_mlp` | **`564.04`** *(R² 0.9800)* | `563.28` *(R² 0.9801)* | `578.35` *(R² 0.9790)* | **`557.79`** *(R² 0.9805)* | **`2585`** vs. `7387` *(**2.86×** lower RMSE)* |
| **Unseen** | **Bank Marketing** *(7n+9c, OpenML 1461)* | `P2B + lp_ft` | `90.47%` *(BalAcc **75.0%**)* | `90.93%` *(> XGB!)* | `90.83%` *(BalAcc 72.4%)* | **`91.11%`** *(73.7%)* | **`87.28%`** vs. `44.82%` *(+42.5 pp)* |

*\*Note: On 1000-class `ALOI`, CPU LightGBM was capped at `n_estimators=80, lr=0.10` to keep runtime practical (`65s`); GPU XGBoost ran up to `1000` trees (`285s`).*

**Highlights from the 9-dataset evaluation:**
- Pure neural `TabJEPA (preset="auto")` **beats XGBoost on 5/9 datasets** (including **2/3 completely unseen OpenML datasets**: `Credit Default` and `Diamonds`) with zero manual tuning.
- Under **40% random test-time missingness** (zero retraining), `TabJEPA` beats `XGBoost-NaN` on **8/9 datasets** and `LightGBM-NaN` on **7/9 datasets**.
- Native `feature_importances_` automatically recovered domain-known top drivers on every unseen dataset (`carat` / `x` / `clarity` on Diamonds; `PAY_0` / `LIMIT_BAL` on Credit Default; `duration` / `month` on Bank Marketing; invariant masses `m_bb` / `m_wwbb` / `m_wbb` on Higgs).
- `S²-JEPA` achieved **`90.2%–94.8%` sparsity** on 7/9 datasets; `JEPA-Loc` reached **`0.8575`** OOD AUROC on Adult `ColSwap` (vs. `0.5518` XGBoost).

### Honest Trade-Offs: When to Use `tabjepa` vs. XGBoost / LightGBM

| Scenario | Recommended Tool | Why |
|---|---|---|
| Large dense/multiclass tables, unlabeled data (`X_unlabeled`), multi-task reuse, noisy/missing inference data, OOD monitoring, or tabular retrieval | **`tabjepa`** (pure neural or `hybrid_xgb`) | Self-supervised JEPA+SADL excels on continuous/high-class manifolds, handles 40–60% NaNs gracefully, and provides zero-label OOD + sparse embeddings natively. |
| Ultra-fast CPU-only training (< 2s) or small clean low-dimensional regression (`D < 12`, zero missingness, no unlabeled data) | **XGBoost / LightGBM** (or `tabjepa` with `readout="hybrid_xgb"`) | GBDTs train in ~0.2–2s on CPU and have an axis-aligned inductive bias that shines on small clean tables like California Housing. |

---

## Scientific Foundations & Acknowledgments

`tabjepa` is a clean-room PyTorch library building on ideas from the following open-source repositories and papers (see [`NOTICE`](https://github.com/hectormh88/tabjepa/blob/main/NOTICE) for full attributions):

* **T-JEPA:** Melo et al., *"T-JEPA: Augmentation-Free Self-Supervised Learning for Tabular Data"* (ICLR 2025, [arXiv:2410.05016](https://arxiv.org/abs/2410.05016), [`jose-melo/t-jepa`](https://github.com/jose-melo/t-jepa), MIT).
* **SADL:** Sun et al., *"SADL: On the Demand-Supply Geometry of Representation Collapse"* ([arXiv:2611.21596](https://arxiv.org/abs/2611.21596), [`zju3dv/SADL`](https://github.com/zju3dv/SADL), MIT).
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
