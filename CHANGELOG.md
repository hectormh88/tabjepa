# Changelog

All notable changes to `tabjepa` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2027-01-02

### Added
- **3D Set & Sequence / 1-to-Many Hierarchical Tabular JEPA (`TabJEPASetRegressor`, `TabJEPASetClassifier`, `BaseTabJEPASet`, `prepare_relational_set`):**
  - Core-only PyTorch implementation (**zero new dependencies** beyond `torch`, `numpy`, `scipy`, `scikit-learn`) validated across **~150 multi-seed GPU runs** spanning 6 datasets (**3 Unordered Sets**: `BlendVisco-Set`, real `CheMixHub Miscible Solvents`, real `CheMixHub ILThermo Viscosity`; **3 Ordered Sequences**: `BlendVisco-Seq`, real Stanford `RelBench rel-f1`, real `NASA C-MAPSS FD002+004` multi-regime turbofans), decisively beating tuned flattened `XGBoost` and `LightGBM` on **5/6 datasets and tying on `RelBench rel-f1`** (`−67.7%` on `BlendVisco-Set`, `−56.0%` on `BlendVisco-Seq`, `−33.4%` on NASA C-MAPSS, `−32.6%` on CheMixHub Miscible, `−4.0%` RMSE / `−16.4%` MAE on ILThermo) and by `−41%` to `−69%` when extrapolating to unseen larger lot/component counts ($L_{\text{test}} > L_{\text{train}}$).
  - **Flexible 3D & Relational Input Ergonomics:** Accepts ragged Python lists of `(L_i, D_c)` arrays/DataFrames, padded 3D `(N, L_max, D_c)` arrays + `child_mask`, dict bundles, or 1-to-many pandas parent-child DataFrames via `prepare_relational_set(parent_df, child_df, group_col, order_col=..., weight_col=...)`. Supports mixed numeric/categorical columns and partial `NaN`s in both parent and child tables.
  - **Unified Dual-Regime Architecture (`ordered=False` vs. `ordered=True`):**
    - `ordered=False` (default): strictly permutation-invariant Set JEPA (`max |Δ pred| < 2e-5`) with magnitude-preserving per-lot PLE + nonlinear `LotTokenizer`, `LayerScale=0.05` DeepSets prior, per-head learnable log-weight attention bias (`β_h · log(w_j · L_i)`), and length-extrapolation-safe `PNA` readout (`[mean, std, max, min, wmean]`) + `TabMHead`.
    - `ordered=True`: length-extrapolating continuous Fourier positional/recency encoding + unidirectional causal GRU (`LayerScale=0.50`) + `h_last` readout.
    - Opt-in `use_summary_skip=True` (`LightRDL` hybrid summary skip) for noisy relational or globally-coupled tables (`RelBench`, `ILThermo`).
  - **Live From-Scratch 3D JEPA Co-Training (`ssl_epochs=0`) & 30% Missing Lot-Sensor Resilience:**
    - Combines unrecoverable 65% contiguous block-feature masking (masked-only loss), permutation-invariant subset / contiguous prefix→future + Delta-Latent prediction (`MTS-JEPA`), `SIGReg` inside `no_dropout`, and a lightweight masked-cell auxiliary value head (`aux_recon_weight=0.50`) supporting `X_unlabeled`.
    - Automatically applies zero-shot 1-step contextual JEPA+Aux imputation on unexpected test-time child `NaN`s (`−18%` to `−21%` vs. supervised Transformer collapse), and supports `missing_robust=True` (`ModDrop`) — beating fair masked-trained 5× XGBoost by `−15.4%` (`BlendVisco-Set`) and `−18.0%` (`NASA C-MAPSS`, beating even clean-sensor XGBoost with 30% dead sensors).
  - **Universal Zero-Label Hybrid Batch & Per-Lot OOD (`enable_ood=True` / `fit_ood()` / `ood_score(..., return_lot_scores=True)`):**
    - Dedicated untouched Pure-SSL snapshot fusing Contextual JEPA Surprise (block-masked intra-lot + leave-one-lot-out cross-lot + contiguous future forecasting) with `SIGReg` Latent Mahalanobis — achieving `0.898` mean Batch AUROC across Marginal Single-Lot (`0.973`, `97.9%` Top-1 faulty-lot localization), Contextual Cross-Lot Mismatch (`0.731–0.752` where every lot individually is 100% ID and per-lot Mahalanobis is random `0.48`), and Sequential Order Violation (`0.990`).
  - **Uncertainty, Conformal, Health & Serialization:** Full support for `predict(return_std=True)`, `predict_uncertainty()`, `predict_interval()`, `predict_set()`, Temperature Scaling, `encode()`, `representation_health()` (`0.0%` dead dims), `explain_config()`, `sklearn.base.clone()`, and single-file `.tjepa` serialization (`format_version=6`).
  - Added 8 comprehensive CPU-only unit tests (`tests/test_set_jepa_v06.py`, 73 tests total), runnable demo `examples/set_sequence_demo.py`, and benchmark figure `docs/figures/tabjepa_set_sequence_benchmark.png`.

### Unchanged
- All 2D tabular (`TabJEPAClassifier`, `TabJEPARegressor`), multimodal (`TabJEPAMultimodal*`), core dependencies, and `v0.1`–`v0.5` `.tjepa` checkpoint loading remain 100% backwards-compatible.

## [0.5.0] - 2027-01-01

### Added
- **Multimodal Tabular + Vision JEPA (`TabJEPAMultimodalClassifier`, `TabJEPAMultimodalRegressor`, `BaseTabJEPAMultimodal`):**
  - Unified `MM-JEPA v3` architecture validated across **66 controlled GPU runs** on 3 public MulTaBench datasets (**CheXpert** 15,000 unique-patient chest X-rays, **PetFinder** 14,652 pet portraits + metadata, **DVM-Car** 20,000 vehicles + pricing metadata) × 2 label regimes (`full`, `semi300`) × 3 seeds × 5 axes + real pixel-level scanner/camera shift TTA.
  - **Optional `tabjepa[vision]` extra (`pillow`, `torchvision`, `transformers`, `timm`) + `tabjepa[full]` extra:** Core `tabjepa` dependencies remain untouched (`torch`, `numpy`, `scipy`, `scikit-learn` only). Precomputed visual token arrays `(N, 65, D)`, `(N, 17, D)`, `(N, D)` run with **zero vision dependencies**.
  - **Pluggable Multi-Layer `8×8` Frozen Vision Extractor (`VisionFeatureExtractor`, `VISION_BACKBONES`):** Built-in aliases `"dinov2"` (`facebook/dinov2-base`), `"dinov3"` (`timm/vit_base_patch16_dinov3.lvd1689m`), `"rad-dino"` (`microsoft/rad-dino`, `518×518` chest X-rays), `"siglip2"` (`google/siglip2-base-patch16-224`), plus any custom Hugging Face or `"timm:<model>"` ID. Supports `image_col` directly inside pandas DataFrames or explicit `images=...` (paths, `PIL.Image`, or precomputed arrays).
  - **Tabular-Conditioned Fine `8×8` Spatial Cross-Attention + Coarse Cross-Modal JEPA Transformer:** 4 learnable Fusion Tokens (`Le MuMo`) + PLE/Linear tabular tokens + 17 coarse visual tokens (`1 CLS + 4×4`), while Fusion Tokens attend directly over all 64 fine `8×8` multi-layer patches (`Perception Encoder` insight). Disentangled `M3-JEPA` modality-gated readout feeds `TabMHead` (`k=16` BatchEnsemble).
  - **Live `AC-JEPA` + `V-JEPA 2.1` Deep+Dense `SALT` Co-Training + `15%` Modality Dropout:** Trains from scratch with frozen variance-preserving orthonormal PCA visual anchor (single global RMS scalar — never per-dim whitened) and `SIGReg` (`no_dropout`) on `[Fusion, Tabular]`. Delivers calibrated `Tab → Vis` SALT imputation when images are missing (`images=None` or `img_valid=False`) and MNAR-guarded (`col_train_miss_rate < 0.25`) `Vis → Tab` imputation under unexpected tabular `NaN`s (8/8 causal ablation wins across `full` and `semi300`).
  - **Dedicated Pure-Unsupervised Zero-Label Cross-Modal OOD (`enable_ood=True` / `fit_ood()` / `ood_score()`):** Trains an untouched `V-JEPA 2.1 + SALT` snapshot (preventing supervised OOD collapse) reaching **`0.8596` AUROC** on wrong-patient chest X-rays (`CheXpert RAD-DINO ML`) and **`0.9437` AUROC** on mismatched car photos (`DVM-Car DINOv3 ML`) with **0 labels**.
  - **Reliability-Gated Selective Zero-Label Visual TTA (`adapt()` / `reset_adaptation()`):** Inspired by `CARAT` (`arXiv:2610.07499`), `SuMi` (`ICLR 2025`), and `JEPA-TTT`, adapts ONLY a compact ~8k-parameter visual calibrator (`tta_gamma`, `tta_beta`, `tta_res_*`, `out_norm`) using Huber source alignment + reliability-gated `Vis → Tab` (`0.08 * rho_tab^3 * shift_gate`) + spatial patch consistency (`DVM-Car` overcast shift `0.2214 → 0.2154`, `−11.9%` vs `XGB+Vis`; `PetFinder DINOv3` camera shift `1.4742 → 1.4529`, `−5.8%` vs `XGB+Vis`). Emits a `UserWarning` if called with `vision_backbone="siglip2"` (documented blur-shift boundary condition).
  - **Calibrated Uncertainty, Split Conformal, Health & Serialization:** Full support for `predict_uncertainty()`, `predict_set()`, `predict_interval()`, `encode()`, `representation_health()` (per-modality `tabular`/`fusion`/`visual` amplitude-gated RankMe), `explain_config()`, `sklearn.base.clone()`, and single-file `.tjepa` serialization (`format_version=5`, excluding frozen ViT weights so checkpoints stay compact ~2–4 MB).
  - Added 9 comprehensive CPU-only multimodal unit tests (`tests/test_multimodal_v05.py`, 65 tests total) and `examples/multimodal_vision_demo.py`.

### Unchanged
- All tabular-only estimators (`TabJEPAClassifier`, `TabJEPARegressor`), defaults, core dependencies, and `v0.1`–`v0.4` `.tjepa` checkpoint loading remain 100% backwards-compatible.

## [0.4.0] - 2027-01-01

### Added
- **Unsupervised JEPA Test-Time Adaptation (`model.adapt()` & `model.reset_adaptation()`):**
  - Adapts early encoder layers (`scope="early"` tokenizer + `LayerNorm`s; also supports `"ln"` and `"all"`) to calibration/scale/sensor covariate shift using **zero shifted labels**, combining frozen-predictor JEPA cross-column consistency, source-manifold latent moment alignment (`tta_tok_mu_`, `tta_tok_std_`), `SIGReg` anti-collapse inside `no_dropout`, and an $L_2$ weight anchor to pre-adaptation weights.
  - Supports non-destructive copying (`inplace=False`) and exact rollback (`reset_adaptation()`).
  - Verified across 16 calibration-drift runs / 8 real datasets (including unseen `taiwanese-bankruptcy` and `heloc`): beats unadapted XGBoost on **15/16 runs (8/8 datasets by mean, `-1.4%` to `-53.3%`)** and unadapted TabJEPA on **14/16 runs**, with the frozen JEPA predictor adding further gain over moment alignment alone on **5/8 datasets** (`helena -5.8%`, `higgs -1.3%`, `jannis -1.2%`). Explicitly documented as opt-in for measurement/calibration drift (not subpopulation/geographic extrapolation).
- **True Joint Semi-Supervised Co-Training (`readout="joint_jepa" | "joint_jepa_skip" | "joint_jepa_auto"`):**
  - Keeps the real `TabularJEPAPredictor` Transformer, EMA target encoder, and `SIGReg`/`SADL` live during supervised TabM training, continuously sampling `X_unlabeled` batches (via both `.fit(..., X_unlabeled=...)` and `.fit_head(..., X_unlabeled=...)`) and synchronizing encoder + predictor for OOD and TTA.
  - Configurable via `jepa_cotrain_weight` (default `0.15`).
  - Verified in the 500-label semi-supervised regime across 14 runs / 8 datasets: beats XGBoost on **9/14 clean / 13/14 missing**, strict `pretrain_epochs=0` (`no_jepa`) on **11/14 clean / 9/14 missing**, and `v0.3` (`masked_auto`) on **8/14 clean / 9/14 missing**.
- **Non-BN Regularization Hardening (`use_no_dropout_reg=True` default) & Amplitude-Gated Health Diagnostics (`model.representation_health()`):**
  - `no_dropout(module)` disables `nn.Dropout*` and `nn.MultiheadAttention.dropout` strictly during the unmasked `SADL`/`SIGReg` pass (inspired by `zju3dv/SADL#16` / `thahoa04/streamsadl`), closing the non-BN `.train()` vs. `.eval()` capacity gap with 0% overhead (`10/16` clean wins, `11/16` missing wins, `12/16` OOD ColSwap wins/ties across 8 datasets).
  - `SADLRegularizer._canonical_transmission` detaches `scale_h` / `scale_z` and scale-normalizes covariances before Cholesky factorization.
  - `model.representation_health(X)` exposes `dead_dims_pct`, `mean_dim_std`, `rankme`, and amplitude-gated `gated_rankme`.
- **Correlation-Block Feature Masking (`mask_strategy="corr_block"`, opt-in):**
  - Unsupervised hierarchical clustering ($1 - |R|$) masks collinear feature twins together during JEPA pretraining (`compute_correlation_blocks`), improving mean clean loss on 3/4 wide tables ($D \ge 50$) while remaining opt-in due to a zero-label OOD ColSwap trade-off.
- **High-Cardinality Categorical Out-of-Fold Target Encoding (`> 128` categories):**
  - `TabularPreprocessor` appends pure-NumPy, leak-free 5-fold out-of-fold empirical-Bayes target encoding (with dedicated missing and unseen-category prior buckets) alongside category frequency for categorical columns with more than `max_ohe_cardinality` (128) levels — serialized natively inside `.tjepa` checkpoints.
- **Serialization & Verification:**
  - `.tjepa` checkpoints persist `joint_jepa`/`joint_jepa_skip` readouts, TTA source moments (`tta_tok_mu`/`tta_tok_std`), `v0.4` config fields, and high-cardinality target-encoding lookup tables while remaining 100% backwards-compatible with `v0.1`–`v0.3` checkpoints.
  - Added 9 dedicated unit tests (`tests/test_jepa_v04.py`, 56 tests total) and updated `examples/superpowers_demo.py`.

### Changed
- `use_no_dropout_reg` defaults to `True` in `BaseTabJEPA` and `ResolvedConfig` (`0%` overhead, consistent OOD & accuracy gains).
- `BaseTabJEPA.fit_head()` now accepts optional `X_unlabeled` for multi-task semi-supervised reuse with `joint_jepa*`.

### Removed
- Removed internal development scratch directory `experiments/` from `main` to keep the library repository focused on production code, tests, examples, and benchmarks (historical research scripts/logs remain accessible in git history at tag `v0.3.0`; all verified `v0.3` and `v0.4` tables and limits remain documented in `README.md`).

### Fixed
- **Documentation (carried from post-0.3.0 audit):** `masked_blend` beats a tuned XGBoost with 40% missing cells on 6/8 datasets, not 8/8 (it ties on Adult and California against an XGBoost trained on ten masked copies). `masked_auto` alone goes from 7/8 to 5/8.

## [0.3.0] - 2026-12-22

### Added
- **Missing-aware readouts (opt-in):** end-to-end training that hides random columns behind a learned per-column mask token, with an exponential moving average of the weights and early stopping on clean + masked validation loss.
  - `readout="masked_blend"` *(recommended, needs `tabjepa[xgb]`)*: `masked_auto` averaged with an XGBoost trained on the data plus a copy with 40% missing cells; one weight chosen on validation. Against a tuned XGBoost on 8 datasets × 5 random partitions it wins on 7/8 with complete data (ties on Adult) and on 8/8 with 40% missing cells, where the rival is also trained with missing cells (6/8 against a stronger rival: see the correction under *0.4.0*).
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
