# Changelog

All notable changes to `tabjepa` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **Documentation:** `masked_blend` beats a tuned XGBoost with 40% missing cells on 6/8 datasets, not 8/8 (it ties on Adult and California). The earlier rival was trained on a single masked copy of the data; the new one sees ten copies with different missing cells. `masked_auto` alone goes from 7/8 to 5/8. No code changes.

## [0.3.0] - 2026-12-22

### Added
- **Missing-aware readouts (opt-in):** end-to-end training that hides random columns behind a learned per-column mask token, with an exponential moving average of the weights and early stopping on clean + masked validation loss.
  - `readout="masked_blend"` *(recommended, needs `tabjepa[xgb]`)*: `masked_auto` averaged with an XGBoost trained on the data plus a copy with 40% missing cells; one weight chosen on validation. Against a tuned XGBoost on 8 datasets × 5 random partitions it wins on 7/8 with complete data (ties on Adult) and on 8/8 with 40% missing cells, where the rival is also trained with missing cells (6/8 against a stronger rival: see the correction under *Unreleased*).
  - `readout="masked_auto"`: trains `masked_tabm` and `masked_tabm_gentle` (stays close to the pretrained encoder; suits wide numeric tables) and keeps the better one on validation.
  - `masked_tabm` also works with `pretrain_epochs=0`.
- `experiments/`: scripts, results and report (in Spanish) behind these numbers. Not included in the PyPI package.

### Unchanged
- `readout="auto"` and every other default behave as in `0.2.0`, and models saved with earlier versions still load.

### Fixed
- **Documentation:** corrected the "9/9 under 40% missingness" claim for `v0.2.0`. It only holds against XGBoost and LightGBM models trained on complete data. Against an XGBoost also trained with missing values, `v0.2.0` loses on all 8 datasets tested (5 random partitions each; ALOI not run).

## [0.2.0] - 2026-12-20

### Added
- **Nonlinear Numerical Tokenizers (`num_embedding="auto" | "ple" | "plr" | "linear"`):**
  - `PLETabularTokenizer` & `PLEEncoderModule`: Leak-free **Tail-Aware Piecewise Linear Encoding** (mode-aware quantile binning allocating full resolution across non-mode tails on zero-inflated columns like `capital-gain`, plus smooth `log1p` boundary extrapolation for out-of-range OOD sensitivity).
  - `PLRTabularTokenizer`: Periodic Fourier numerical embeddings (`sin/cos(2π c·x) + x`) paired with a pure-NumPy leak-free Quantile-Normal lookup transform (`[-5, 5]`).
- **`LeJEPA / SIGReg` Anti-Collapse (`anti_collapse="auto" | "sigreg" | "sadl" | "sadl_sigreg" | "visreg" | "none"`):**
  - `SIGRegRegularizer` (Balestriero & LeCun, `arXiv:2511.08544`): $O(N \cdot d \cdot M)$ Epps-Pulley 1D random-projection characteristic-function Gaussianity loss paired with EMA target encoding (`SIGReg + EMA`). Faster than SADL and stronger across classification accuracy and OOD detection.
- **`TabM` Parameter-Efficient Ensembling Readouts (`readout="auto" | "frozen_tabm" | "lp_ft_tabm" | "lp_ft_tabm_skip"`):**
  - `BatchEnsembleLinear`, `TabMHead`, and `FineTuneTabM` (Gorishniy et al., ICLR 2025) with Rademacher input adapters, mean-of-member-losses training, optional Tail-Aware PLE skip branch, and native epistemic uncertainty (`predict_uncertainty()`, `predict(..., return_std=True)`).
  - Automatic scaling (`tabm_k=8` for `n_classes >= 200` or `preset="fast"`, `16` otherwise).
- **`HL-Gauss` Distributional Regression (`regression_loss="auto" | "hl_gauss" | "mse"`):**
  - `HLGaussCodec` (51 Gaussian-smoothed histogram bins) eliminating NaN extrapolation blow-up, tightening conformal intervals by ~23%, and unlocking native `TabJEPARegressor.predict_quantiles()`.
- **`Var-T-JEPA` Variational Pretraining (`target_loss="variational"`):**
  - `VarTJEPAPredictor` (Gögl et al., ICML 2026, `arXiv:2603.20111`) predicting conditional Gaussian `(\mu, \log\sigma^2)` with heteroscedastic $\beta$-NLL training and automatic NLL-calibrated `JEPA-Loc` OOD scoring.
- **Calibration & Split Conformal Prediction (`calibrate=True`):**
  - Automatic post-hoc Temperature Scaling for classification (`temperature_`, `compute_ece()`).
  - Guaranteed finite-sample Split Conformal Prediction via `TabJEPARegressor.predict_interval(X, alpha=0.10)` (adaptive) and `TabJEPAClassifier.predict_set(X, alpha=0.10)` (LAC).
- **Serialization (`format_version=3`):**
  - Single-file `.tjepa` checkpoints persist PLE/QN tables, `TabM` + `HL-Gauss` codecs, `VarTJEPAPredictor`, Temperature Scaling, and conformal scores while remaining backwards-compatible with `v0.1.0` (`format_version=2`) checkpoints.

### Changed
- `preset="auto"` now selects `PLR + SIGReg` for wider classification tables ($D > 16$), `PLE + SIGReg` for compact classification, `PLE + SADL + HL-Gauss` for compact regression ($D \le 16$), `linear` for tiny tables ($N < 1000$), and runs the `TabM` readout tournament (`frozen_tabm`, `lp_ft_tabm`, `lp_ft_tabm_skip`).
- Pure neural `TabJEPA v0.2.0` advances from **5/9 → 7/9** clean wins vs. XGBoost (**3/3 unseen OpenML**) and from **8/9 → 9/9** (XGBoost) / **7/9 → 9/9** (LightGBM) under 40% test-time missingness, against GBDTs trained only on complete data (see the correction under *0.3.0*).
- *(Ablation note: `ModernNCA` retrieval readouts and EMA-free `LeJEPA` were benchmarked across 5 real datasets and excluded because `TabM` and `SIGReg + EMA` strictly outperformed them in accuracy, 40% NaN resilience, and OOD detection.)*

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
