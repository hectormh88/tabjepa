# Changelog

All notable changes to `tabjepa` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-20

### Added
- **Clean-room Tabular JEPA + SADL engine (`src/tabjepa/`):**
  - GPU-native `TabularTokenizer`, `TabularJEPAEncoder`, and `TabularJEPAPredictor` with unit-scale `1D sin/cos` positional embeddings covering all `D` feature columns.
  - `SADLRegularizer` (`VISReg(eps=1e-12)` + `CanonicalCapacityMatching`) preventing non-BN representation collapse.
  - Empirical `preset="auto"` resolver applying the $T/d \le 0.25$ visible-supervision phase law (`P2A` / `P2B`), parameter-free target `LayerNorm + L1`, TF32 matmul parity, and `CARE` on dense numeric tables.
  - Modular Dec 2026 mechanisms selectable via `feature_suppression`: `care`, `diff_mask`, `cib`, `anchor`, and `care_diff`.
- **XGBoost / scikit-learn compatible estimators (`TabJEPAClassifier`, `TabJEPARegressor`):**
  - Full `Pipeline`, `clone`, `cross_val_score`, `GridSearchCV`, `class_weight` (`"balanced"` / `dict`), and `sample_weight` support.
  - Downstream readout tournament (`readout="auto"`): `frozen_mlp`, pure-`fp32` `lp_ft`, `lp_ft_skip`, and optional `hybrid_xgb`.
  - Reusable multi-task pretraining via `.pretrain(X_unlabeled)`, `.clone_pretrained()`, and `.fit_head(X, y)`.
  - Native `feature_importances_` and zero-label `.column_diagnostics(X)`.
  - Automatic VRAM-safe pinned-memory streaming for large tables (`vram_stream_threshold_mb`).
  - Single-file `.tjepa` serialization (`.save_model()` / `.load_model()`) with exact TF32 precision restoration.
- **Four native self-supervised superpowers:**
  - Semi-supervised pretraining (`X_unlabeled`).
  - In-distribution JEPA predictor latent imputation for test-time missing values (`NaN`).
  - Zero-label `JEPA-Loc` OOD & corruption scoring (`.ood_score()`).
  - `S²-JEPA` self-sparsifying CSR embeddings and exact cosine search (`.fit_sparse_index()`, `.encode(sparse=True)`, `.search()`).
- **Verification & benchmarks:**
  - 22 unit tests verified on CPU (Python 3.10–3.12) and GPU.
  - Reproducible 9-dataset benchmark suite (6 standard T-JEPA datasets + 3 unseen OpenML datasets) vs. XGBoost and LightGBM.
