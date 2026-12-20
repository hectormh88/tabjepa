# `tabjepa`

**Self-supervised Tabular Joint-Embedding Predictive Architecture (`T-JEPA + SADL`) with an XGBoost / scikit-learn API — plus four native capabilities decision trees cannot offer.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org)

`tabjepa` distills the empirical laws discovered across **255 controlled tabular JEPA experiments** (see [`t-jepa-sadl-benchmark`](https://github.com/hectormh88/t-jepa-sadl-benchmark)) and late-2026 JEPA research (`SADL`, `360°-JEPA`, `CARE`, `SphereShift-JEPA`, `CIB-JEPA`, `JEPA-Loc`, `S²-JEPA`) into a clean, modular Python library designed to **rival XGBoost in accuracy while adding native self-supervised superpowers**:

1. **Semi-supervised learning (`X_unlabeled`):** Pretrain on millions of unlabeled rows and fine-tune on small labeled subsets.
2. **Native missing-value latent imputation:** When features drop out unexpectedly at inference (`NaN`), the pretrained JEPA predictor imputes missing column latents directly without retraining — avoiding `XGBoost-NaN`'s collapse (`+46.9 pp` on Adult at 60% missingness).
3. **Zero-label OOD & corruption detection (`model.ood_score(X)`):** Uses `JEPA-Loc` latent predictive inconsistency to flag covariate shift, sensor noise, and cross-column swaps (`0.90–1.00` AUROC where XGBoost uncertainty sits near random `0.38–0.68`).
4. **Self-sparsifying embeddings & similarity search (`S²-JEPA`):** Produces ~90–94% sparse CSR row vectors (`17×–127×` smaller than dense flat embeddings) for exact nearest-neighbor retrieval, lookalike search, and tabular RAG.

---

## Installation

```bash
# Core library (PyTorch + NumPy + SciPy + scikit-learn)
pip install -e .

# With pandas DataFrame support and optional Hybrid JEPA-Boost (XGBoost) readout
pip install -e ".[all]"
```

With [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv
uv pip install -e ".[dev]"
```

---

## Quickstart (XGBoost-Style Ergonomics)

```python
from tabjepa import TabJEPAClassifier, TabJEPARegressor

# 1. Familiar fit/predict API with empirical `auto` rules
model = TabJEPAClassifier(
    preset="auto",           # applies T/d phase law, SADL, target LN+L1, precision parity
    readout="auto",          # compares Frozen MLP, fp32 LP-FT, and LP-FT+RawSkip on val
)

# Accepts pandas DataFrames or NumPy arrays, mixed categorical/numerical columns, NaNs,
# and optional unlabeled rows for self-supervised pretraining:
model.fit(X_train, y_train, X_unlabeled=X_unlabeled, eval_set=(X_val, y_val))

# Transparent summary of every automatic choice made for your schema:
print(model.explain_config())

# 2. Standard predictions (handles test-time NaNs natively)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)

# 3. Native JEPA superpowers on the exact same fitted model
ood_scores = model.ood_score(X_test)                   # JEPA-Loc zero-label anomaly score
sparse_emb = model.encode(X_test, sparse=True)         # S²-JEPA ~92% sparse embeddings
indices, sims = model.search(X_test, k=10)             # exact cosine similarity retrieval

# 4. Single-file serialization (weights, preprocessor, OOD calibrator, sparse index, TF32 parity)
model.save_model("my_model.tjepa")
loaded = TabJEPAClassifier.load_model("my_model.tjepa")
```

---

## Modular Knobs & Empirical `auto` Rules

Because no single self-supervised regularizer is universally optimal across every tabular regime (compact vs. high-dimensional, dense vs. sparse, numeric vs. mixed), `tabjepa` exposes each validated mechanism as an explicit parameter while providing a transparent `preset="auto"` baseline:

| Parameter | Options | Empirical `"auto"` Default |
|---|---|---|
| `anti_collapse` | `"sadl"`, `"visreg"`, `"none"` | `"sadl"` (`VISReg(eps=1e-12)` + `CanonicalCapacityMatching`, eliminating non-BN Transformer collapse). |
| `target_loss` | `"ln_l1"`, `"mse"` | `"ln_l1"` (parameter-free `F.layer_norm` + L1; universal variance reduction & sparse rescue). |
| `visible_weight` | `"auto"` or `float` | `0.5` when $T/d \le 0.25$ (`P2B`), `0.0` when $T/d > 0.25$ (`P2A` — avoids visible-echo contraction). |
| `feature_suppression` | `"auto"`, `"none"`, `"care"`, `"diff_mask"`, `"cib"`, `"anchor"`, `"care_diff"` | `"care"` on dense numeric tables ($D \ge 16, T/d \le 0.30$), `"none"` on sparse/mixed tables. |
| `readout` | `"auto"`, `"frozen_mlp"`, `"lp_ft"`, `"lp_ft_skip"`, `"hybrid_xgb"` | Evaluates `frozen_mlp`, pure-`fp32` `lp_ft`, and `lp_ft_skip` (plus `hybrid_xgb` if `include_hybrid_in_auto=True`) on validation after one pretraining run. |
| `missing_strategy` | `"auto"`, `"latent"`, `"median"` | `"latent"` (in-distribution JEPA predictor imputation) for $D \ge 12$ non-sparse tables, `"median"` otherwise. |
| `encoder_size` | `"auto"`, `"tiny"`, `"base"` | `"tiny"` (`~67K` params, fast/compact) for small tables or `preset="fast"`; `"base"` (`~1.8M`) otherwise. |

Need automated search over pretraining objectives as well? Use `model.auto_tune(X, y, time_budget_sec=300)` to benchmark `none`, `care`, `diff_mask`, and `cib` on validation and keep the winner.

---

## Benchmark Summary (6 Official T-JEPA Datasets)

Multi-seed reference results from our underlying empirical study ([`t-jepa-sadl-benchmark`](https://github.com/hectormh88/t-jepa-sadl-benchmark) + Phase 3 validation, 3 paired seeds on dense/mixed datasets):

| Dataset (Metric) | XGBoost | Raw MLP | Scratch Transf. | TabJEPA (`LP-FT / FT+R`) | Hybrid (`JEPA-Boost`) | Zero-Label OOD (`JEPA-Loc` vs. XGB-Unc) |
|---|---:|---:|---:|---:|---:|---|
| **Higgs** *(Acc ↑)* | `72.53%` *(AUC 0.803)* | `70.67%` | `52.18%` *(col.)* | **`72.27%`** (`CARE`; `s0`: **`73.14%`**, `AUC 0.811`) | `72.19%` | Drift **`0.982`** / Shift **`1.000`** vs. `0.448 / 0.375` |
| **Helena** *(100-cls Acc ↑)* | `37.03%` | `36.13%` | `36.40%` | **`37.09%`** *(> XGB! `CIB s0`: **`38.59%`**)* | `36.64%` | Drift **`0.963`** / Shift **`0.996`** vs. `0.644 / 0.667` |
| **ALOI** *(1000-cls Acc ↑)* | `95.06%` | `96.95%` | `96.73%` | **`96.90%`** *(+1.84 pp > XGB!)* | `92.40%` | `S²-JEPA`: **`127×`** index compression |
| **Jannis** *(4-cls Acc ↑)* | `71.83%` | `69.95%` | `72.13%` | `70.96%` *(+1.01 pp > Raw)* | `71.59%` *(s0: `72.00%`)* | Drift **`0.894`** / Shift **`0.996`** vs. `0.522 / 0.402` |
| **Adult** *(Mixed Acc ↑)* | `87.14%` | `85.47%` | `85.79%` | `85.84%` *(60% miss: **`80.75%`** vs. `33.9%` XGB-NaN)* | `87.01%` *(CIB s0: **`87.31%`**)* | ColSwap **`0.735`** vs. `0.527` XGB / `0.524` IsoFor |
| **California** *(RMSE ↓)* | `0.3927` | `0.4674` | `0.4684` | `0.4244` *(1% labels: **`0.617`** < `0.626` XGB)* | `0.3991` *(DiffMask s0: **`0.3927`**)* | `S²-JEPA` kNN: **`0.508`** < `0.555` Raw (`17×` smaller) |

---

## Scientific Foundations & Acknowledgments

`tabjepa` is a clean-room PyTorch library building on ideas from the following open-source repositories and papers (see [`NOTICE`](NOTICE) for full attributions):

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

Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

> **AI-Assisted Development Note:** This library, its experimental protocol, and its verification suite were designed and developed with assistance from **Gemini 4 Neon** via **Google Antigravity**. All empirical benchmarks, numerical invariants, and unit tests were executed and verified locally on real datasets.
