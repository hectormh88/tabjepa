"""Scikit-learn / XGBoost-style high-level estimators: TabJEPAClassifier & TabJEPARegressor."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import train_test_split

from tabjepa.architecture import (
    FineTuneTabJEPA,
    FineTuneTabM,
    HLGaussCodec,
    MissingAwareTabM,
    TabMHead,
    TabularJEPAEncoder,
    TabularJEPAPredictor,
    TabularMLP,
    VarTJEPAPredictor,
)
from tabjepa.config import DatasetProfile, ResolvedConfig, profile_dataset, resolve_config
from tabjepa.preprocess import TabularPreprocessor
from tabjepa.pretrain import extract_embeddings, pretrain_tabjepa
from tabjepa.readout import (
    HybridXGBReadout,
    MaskedBlendReadout,
    TabMReadoutBundle,
    fit_frozen_mlp,
    fit_frozen_tabm,
    fit_hybrid_xgb,
    fit_joint_jepa_tabm,
    fit_lp_ft,
    fit_lp_ft_tabm,
    fit_masked_blend,
    fit_masked_tabm,
    predict_tabm_bundle,
    require_xgboost,
)
from tabjepa.sadl import compute_representation_health
from tabjepa.superpowers import (
    JEPALocOODDetector,
    S2SparseIndex,
    adapt_jepa_tta,
    apply_temperature,
    compute_column_diagnostics,
    compute_conformal_cls_scores,
    compute_conformal_reg_scores,
    conformal_quantile,
    fit_temperature_scaling,
    latent_impute_embeddings,
)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class BaseTabJEPA(BaseEstimator):
    """Base scikit-learn compatible estimator for TabJEPA with XGBoost-style ergonomics."""

    _task_hint: str = "binary"

    def __init__(
        self,
        *,
        preset: str = "auto",
        encoder_size: str = "auto",
        num_embedding: str = "auto",
        anti_collapse: str = "auto",
        mask_strategy: str = "uniform",
        use_no_dropout_reg: bool = True,
        target_loss: str = "ln_l1",
        visible_weight: str | float = "auto",
        feature_suppression: str = "auto",
        readout: str = "auto",
        jepa_cotrain_weight: float = 0.15,
        regression_loss: str = "auto",
        tabm_k: str | int = "auto",
        calibrate: bool = True,
        include_hybrid_in_auto: bool = False,
        missing_strategy: str = "auto",
        cat_features: list[int | str] | None = None,
        class_weight: str | dict[Any, float] | None = None,
        pretrain_epochs: int | None = None,
        batch_size: int | None = None,
        pretrain_lr: float | None = None,
        sadl_demand_weight: float = 0.2,
        sadl_supply_weight: float = 0.05,
        sigreg_weight: float = 0.5,
        mlp_hidden: int | None = None,
        val_fraction: float = 0.15,
        use_amp_bf16: bool = True,
        compute_importances: bool = True,
        vram_stream_threshold_mb: float = 256.0,
        device: str = "auto",
        random_state: int = 42,
        verbose: bool = False,
    ) -> None:
        self.preset = preset
        self.encoder_size = encoder_size
        self.num_embedding = num_embedding
        self.anti_collapse = anti_collapse
        self.mask_strategy = mask_strategy
        self.use_no_dropout_reg = use_no_dropout_reg
        self.target_loss = target_loss
        self.visible_weight = visible_weight
        self.feature_suppression = feature_suppression
        self.readout = readout
        self.jepa_cotrain_weight = jepa_cotrain_weight
        self.regression_loss = regression_loss
        self.tabm_k = tabm_k
        self.calibrate = calibrate
        self.include_hybrid_in_auto = include_hybrid_in_auto
        self.missing_strategy = missing_strategy
        self.cat_features = cat_features
        self.class_weight = class_weight
        self.pretrain_epochs = pretrain_epochs
        self.batch_size = batch_size
        self.pretrain_lr = pretrain_lr
        self.sadl_demand_weight = sadl_demand_weight
        self.sadl_supply_weight = sadl_supply_weight
        self.sigreg_weight = sigreg_weight
        self.mlp_hidden = mlp_hidden
        self.val_fraction = val_fraction
        self.use_amp_bf16 = use_amp_bf16
        self.compute_importances = compute_importances
        self.vram_stream_threshold_mb = vram_stream_threshold_mb
        self.device = device
        self.random_state = random_state
        self.verbose = verbose

    # ---------------- Internal Split, Input & Weight Helpers ----------------

    def _split_train_val(
        self,
        X: Any,
        y: np.ndarray,
        sample_weight: np.ndarray | None,
        eval_set: tuple[Any, Any] | None,
    ) -> tuple[Any, np.ndarray, np.ndarray | None, Any, np.ndarray, np.ndarray | None]:
        y_arr = np.asarray(y).reshape(-1)
        sw_arr = (
            np.asarray(sample_weight, dtype=np.float32).reshape(-1)
            if sample_weight is not None
            else None
        )
        if sw_arr is not None and len(sw_arr) != len(y_arr):
            raise ValueError(f"sample_weight length {len(sw_arr)} != y length {len(y_arr)}")

        if eval_set is not None:
            X_va, y_va = eval_set
            return X, y_arr, sw_arr, X_va, np.asarray(y_va).reshape(-1), None

        n = len(y_arr)
        val_size = max(8, int(round(n * self.val_fraction)))
        val_size = min(val_size, max(2, n // 2))
        strat = None
        if self._task_hint != "regression":
            _, cnts = np.unique(y_arr, return_counts=True)
            if cnts.min() >= 2 and val_size >= len(cnts):
                strat = y_arr
        idx = np.arange(n)
        tr_idx, va_idx = train_test_split(
            idx, test_size=val_size, random_state=self.random_state, stratify=strat
        )
        sw_tr = sw_arr[tr_idx] if sw_arr is not None else None
        sw_va = sw_arr[va_idx] if sw_arr is not None else None
        if hasattr(X, "iloc"):
            return X.iloc[tr_idx], y_arr[tr_idx], sw_tr, X.iloc[va_idx], y_arr[va_idx], sw_va
        X_arr = np.asarray(X)
        return X_arr[tr_idx], y_arr[tr_idx], sw_tr, X_arr[va_idx], y_arr[va_idx], sw_va

    def _resolve_sample_weights(
        self,
        y_tr_orig: np.ndarray,
        y_va_orig: np.ndarray,
        sw_tr: np.ndarray | None,
        sw_va: np.ndarray | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if self._task_hint == "regression" or self.class_weight is None:
            return sw_tr, sw_va

        uniq, cnts = np.unique(y_tr_orig, return_counts=True)
        n_tr = float(len(y_tr_orig))
        n_cls = float(len(uniq))

        if self.class_weight == "balanced":
            cw_map = {cls: n_tr / (n_cls * float(c)) for cls, c in zip(uniq, cnts)}
        elif isinstance(self.class_weight, dict):
            cw_map = {cls: float(self.class_weight.get(cls, 1.0)) for cls in uniq}
        else:
            raise ValueError(
                f"class_weight must be None, 'balanced', or dict, got {self.class_weight!r}"
            )

        w_tr_cls = np.array([cw_map.get(v, 1.0) for v in y_tr_orig], dtype=np.float32)
        w_va_cls = np.array([cw_map.get(v, 1.0) for v in y_va_orig], dtype=np.float32)
        out_tr = w_tr_cls * sw_tr if sw_tr is not None else w_tr_cls
        out_va = w_va_cls * sw_va if sw_va is not None else w_va_cls
        return out_tr, out_va

    def _build_resolve_kwargs(self, _override_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
        kw: dict[str, Any] = dict(
            preset=self.preset,
            encoder_size=self.encoder_size,
            num_embedding=self.num_embedding,
            anti_collapse=self.anti_collapse,
            mask_strategy=self.mask_strategy,
            use_no_dropout_reg=self.use_no_dropout_reg,
            target_loss=self.target_loss,
            visible_weight=self.visible_weight,
            feature_suppression=self.feature_suppression,
            readout=self.readout,
            jepa_cotrain_weight=self.jepa_cotrain_weight,
            regression_loss=self.regression_loss,
            tabm_k=self.tabm_k,
            calibrate=self.calibrate,
            missing_strategy=self.missing_strategy,
            pretrain_epochs=self.pretrain_epochs,
            batch_size=self.batch_size,
            pretrain_lr=self.pretrain_lr,
            sadl_demand_weight=self.sadl_demand_weight,
            sadl_supply_weight=self.sadl_supply_weight,
            sigreg_weight=self.sigreg_weight,
            mlp_hidden=self.mlp_hidden,
            use_amp_bf16=self.use_amp_bf16,
            vram_stream_threshold_mb=self.vram_stream_threshold_mb,
        )
        if _override_cfg:
            kw.update(_override_cfg)
        return kw

    def _prepare_views(self, X: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Transform `X` into `(X_model, X_raw, X_ple_skip, miss_mask)` consistently."""
        X_jepa, X_raw, miss = self.preprocessor_.transform(X)
        X_model = self.preprocessor_.transform_for_model(X_jepa, self.config_.num_embedding)
        X_ple = self.preprocessor_.transform_ple_skip(X_jepa, X_raw)
        return X_model, X_raw, X_ple, miss

    # ---------------- Reusable Unsupervised Pretraining ----------------

    def pretrain(
        self,
        X_unlabeled: Any,
        *,
        _override_cfg: dict[str, Any] | None = None,
    ) -> "BaseTabJEPA":
        """Self-supervised TabJEPA pretraining with zero labels.

        Once pretrained, call `.fit_head(X, y)` (or `.clone_pretrained().fit_head(...)`)
        to train one or multiple downstream tasks in seconds without repeating pretraining.
        Zero-label superpowers (`.ood_score()`, `.encode()`, `.search()`,
        `.column_diagnostics()`) work immediately after `.pretrain()`.
        """
        dev = _resolve_device(self.device)
        self.device_ = dev

        pre = TabularPreprocessor(cat_features=self.cat_features)
        pre.fit(X_unlabeled, y=None, task_type=self._task_hint)
        self.preprocessor_ = pre
        self.n_features_in_ = pre.n_features_in_
        if hasattr(X_unlabeled, "columns"):
            self.feature_names_in_ = np.asarray(pre.feature_names_, dtype=object)

        X_pre_jepa, _, miss_pre = pre.transform(X_unlabeled)
        miss_frac = float(miss_pre.mean()) if miss_pre.size > 0 else 0.0
        X_num_slice = X_pre_jepa[:, pre.num_indices_] if len(pre.num_indices_) > 0 else None

        prof = profile_dataset(
            X_num=X_num_slice,
            n_samples=len(X_pre_jepa),
            n_features=pre.n_features_in_,
            n_cat=len(pre.cat_indices_),
            missing_fraction=miss_frac,
            task_type=self._task_hint,
            n_classes=1 if self._task_hint == "regression" else 2,
        )
        self.profile_: DatasetProfile = prof
        cfg = resolve_config(prof, **self._build_resolve_kwargs(_override_cfg))
        self.config_: ResolvedConfig = cfg

        if dev.type == "cuda":
            torch.set_float32_matmul_precision(cfg.tf32_matmul_precision)

        if self.verbose:
            print(self.explain_config(fitted_only=False), flush=True)

        X_pre_model = pre.transform_for_model(X_pre_jepa, cfg.num_embedding)

        pt = pretrain_tabjepa(
            X_unlabeled_jepa=X_pre_model,
            num_indices=pre.num_indices_,
            cardinalities=pre.cardinalities_,
            cfg=cfg,
            seed=self.random_state,
            device=dev,
            verbose=self.verbose,
            ple_bins=pre.ple_bins_tuple(),
        )
        self.context_encoder_: TabularJEPAEncoder = pt["context_encoder"]
        self.target_encoder_: TabularJEPAEncoder = pt["target_encoder"]
        self.predictor_: TabularJEPAPredictor = pt["predictor"]
        self.pretrain_history_: list[dict[str, float]] = pt["history"]
        self.pretrain_time_sec_: float = pt["pretrain_time_sec"]
        self.used_streaming_: bool = bool(pt["used_streaming"])

        rng = np.random.default_rng(self.random_state)
        if len(X_pre_model) > 50_000:
            stat_x = X_pre_model[rng.choice(len(X_pre_model), 50_000, replace=False)]
        else:
            stat_x = X_pre_model
        emb_stat = extract_embeddings(self.target_encoder_, stat_x, device=dev)
        self.tok_mu_: np.ndarray = emb_stat.mean(axis=0).astype(np.float32)
        self.tok_std_: np.ndarray = emb_stat.std(axis=0).clip(min=1e-4).astype(np.float32)
        self._train_emb_cache_: np.ndarray | None = emb_stat if len(X_pre_model) <= 50_000 else None

        self.ood_detector_ = JEPALocOODDetector(
            n_splits=cfg.ood_n_splits, seed=self.random_state
        ).fit(
            self.context_encoder_,
            self.target_encoder_,
            self.predictor_,
            X_pre_model,
            device=dev,
        )
        self.sparse_index_: S2SparseIndex | None = None
        self.is_pretrained_: bool = True
        self.readout_name_: str | None = None
        self.readout_model_: Any = None
        self.readout_val_loss_: float = float("nan")
        self.readout_leaderboard_: dict[str, float] = {}
        self.feature_importances_: np.ndarray | None = None
        self.temperature_: float = 1.0
        self.conformal_scores_: np.ndarray | None = None
        self.conformal_adaptive_: bool = False
        return self

    def clone_pretrained(self, target_cls: type["BaseTabJEPA"] | None = None) -> "BaseTabJEPA":
        """Clone a pretrained backbone (optionally switching Classifier <-> Regressor) for multi-task reuse."""
        self._check_pretrained()
        cls = target_cls if target_cls is not None else self.__class__
        est = cls(**self.get_params())
        est.device_ = self.device_
        est.preprocessor_ = copy.deepcopy(self.preprocessor_)
        est.n_features_in_ = self.n_features_in_
        if hasattr(self, "feature_names_in_"):
            est.feature_names_in_ = self.feature_names_in_.copy()
        est.profile_ = copy.deepcopy(self.profile_)
        est.config_ = copy.deepcopy(self.config_)
        est.context_encoder_ = copy.deepcopy(self.context_encoder_)
        est.target_encoder_ = copy.deepcopy(self.target_encoder_)
        est.predictor_ = copy.deepcopy(self.predictor_)
        est.pretrain_history_ = list(self.pretrain_history_)
        est.pretrain_time_sec_ = self.pretrain_time_sec_
        est.used_streaming_ = getattr(self, "used_streaming_", False)
        est.tok_mu_ = self.tok_mu_.copy()
        est.tok_std_ = self.tok_std_.copy()
        est._train_emb_cache_ = None
        est.ood_detector_ = copy.deepcopy(self.ood_detector_)
        est.sparse_index_ = None
        est.is_pretrained_ = True
        est.readout_name_ = None
        est.readout_model_ = None
        est.readout_val_loss_ = float("nan")
        est.readout_leaderboard_ = {}
        est.feature_importances_ = None
        est.temperature_ = 1.0
        est.conformal_scores_ = None
        est.conformal_adaptive_ = False
        return est

    def fit_head(
        self,
        X: Any,
        y: Any,
        sample_weight: Any | None = None,
        *,
        X_unlabeled: Any | None = None,
        eval_set: tuple[Any, Any] | None = None,
    ) -> "BaseTabJEPA":
        """Fit only the downstream readout head on top of an already-pretrained TabJEPA backbone."""
        self._check_pretrained()
        if self.readout == "masked_blend":
            require_xgboost(self.readout)
        dev = self.device_
        if dev.type == "cuda":
            torch.set_float32_matmul_precision(self.config_.tf32_matmul_precision)

        X_tr_obj, y_tr_orig, sw_tr, X_va_obj, y_va_orig, sw_va = self._split_train_val(
            X, np.asarray(y), sample_weight, eval_set
        )
        self.preprocessor_.fit_target(y_tr_orig, task_type=self._task_hint)
        if self.preprocessor_.classes_ is not None:
            self.classes_ = self.preprocessor_.classes_
        elif hasattr(self, "classes_"):
            delattr(self, "classes_")

        X_tr_model, X_tr_raw, X_tr_ple, miss_tr = self._prepare_views(X_tr_obj)
        X_va_model, X_va_raw, X_va_ple, miss_va = self._prepare_views(X_va_obj)
        y_tr = self.preprocessor_.transform_target(y_tr_orig)
        y_va = self.preprocessor_.transform_target(y_va_orig)
        w_tr, w_va = self._resolve_sample_weights(y_tr_orig, y_va_orig, sw_tr, sw_va)

        n_classes = len(self.preprocessor_.classes_) if self.preprocessor_.classes_ is not None else 1
        self.profile_.task_type = self.preprocessor_.task_type_
        self.profile_.n_classes = int(n_classes)
        if self.mlp_hidden is None:
            self.config_.mlp_hidden = 512 if n_classes >= 20 else 256
        if self.tabm_k == "auto":
            self.config_.tabm_k = 8 if n_classes >= 200 else (8 if self.preset == "fast" else 16)
        if self.regression_loss == "auto":
            self.config_.regression_loss = (
                "hl_gauss" if self.preprocessor_.task_type_ == "regression" else "mse"
            )
        self.config_.readout = self.readout
        self.config_.calibrate = bool(self.calibrate)

        emb_tr = extract_embeddings(self.target_encoder_, X_tr_model, device=dev)
        emb_va = extract_embeddings(self.target_encoder_, X_va_model, device=dev)
        self._train_emb_cache_ = emb_tr

        X_unlab_model = (
            self._prepare_views(X_unlabeled)[0] if X_unlabeled is not None else None
        )
        self._fit_readout_stage(
            X_tr_model=X_tr_model,
            X_tr_raw=X_tr_raw,
            X_tr_ple=X_tr_ple,
            emb_tr=emb_tr,
            y_tr=y_tr,
            w_tr=w_tr,
            X_va_model=X_va_model,
            X_va_raw=X_va_raw,
            X_va_ple=X_va_ple,
            emb_va=emb_va,
            y_va=y_va,
            w_va=w_va,
            n_classes=n_classes,
            miss_tr=miss_tr,
            miss_va=miss_va,
            X_unlabeled_model=X_unlab_model,
        )
        return self

    def _fit_readout_stage(
        self,
        *,
        X_tr_model: np.ndarray,
        X_tr_raw: np.ndarray,
        X_tr_ple: np.ndarray,
        emb_tr: np.ndarray,
        y_tr: np.ndarray,
        w_tr: np.ndarray | None,
        X_va_model: np.ndarray,
        X_va_raw: np.ndarray,
        X_va_ple: np.ndarray,
        emb_va: np.ndarray,
        y_va: np.ndarray,
        w_va: np.ndarray | None,
        n_classes: int,
        miss_tr: np.ndarray,
        miss_va: np.ndarray,
        X_unlabeled_model: np.ndarray | None = None,
    ) -> None:
        cfg = self.config_
        pre = self.preprocessor_
        dev = self.device_

        if cfg.readout == "auto":
            candidates = ["frozen_tabm", "lp_ft_tabm", "lp_ft_tabm_skip"]
            if self.include_hybrid_in_auto:
                try:
                    import xgboost  # noqa: F401

                    candidates.append("hybrid_xgb")
                except ImportError:
                    pass
        elif cfg.readout in ("masked_auto", "masked_blend"):
            candidates = ["masked_tabm", "masked_tabm_gentle"]
        elif cfg.readout == "joint_jepa_auto":
            candidates = ["joint_jepa", "joint_jepa_skip"]
        else:
            candidates = [cfg.readout]

        leaderboard: dict[str, float] = {}
        best_name = ""
        best_val = float("inf")
        best_obj: Any = None
        best_pred_sync: TabularJEPAPredictor | None = None

        for cand in candidates:
            if cand == "frozen_tabm":
                obj, vl = fit_frozen_tabm(
                    emb_tr,
                    y_tr,
                    emb_va,
                    y_va,
                    pre.task_type_,
                    n_classes,
                    cfg,
                    self.random_state,
                    dev,
                    sample_weight_tr=w_tr,
                    sample_weight_va=w_va,
                )
            elif cand == "lp_ft_tabm":
                obj, vl = fit_lp_ft_tabm(
                    self.target_encoder_,
                    X_tr_model,
                    y_tr,
                    X_va_model,
                    y_va,
                    pre.task_type_,
                    n_classes,
                    cfg,
                    self.random_state,
                    dev,
                    emb_tr_cached=emb_tr,
                    emb_va_cached=emb_va,
                    sample_weight_tr=w_tr,
                    sample_weight_va=w_va,
                )
            elif cand == "lp_ft_tabm_skip":
                obj, vl = fit_lp_ft_tabm(
                    self.target_encoder_,
                    X_tr_model,
                    y_tr,
                    X_va_model,
                    y_va,
                    pre.task_type_,
                    n_classes,
                    cfg,
                    self.random_state,
                    dev,
                    X_tr_skip=X_tr_ple,
                    X_va_skip=X_va_ple,
                    emb_tr_cached=emb_tr,
                    emb_va_cached=emb_va,
                    sample_weight_tr=w_tr,
                    sample_weight_va=w_va,
                )
            elif cand in ("masked_tabm", "masked_tabm_gentle"):
                obj, vl = fit_masked_tabm(
                    self.target_encoder_,
                    (X_tr_model, X_tr_ple, miss_tr),
                    y_tr,
                    (X_va_model, X_va_ple, miss_va),
                    y_va,
                    pre.task_type_,
                    n_classes,
                    cfg,
                    self.random_state,
                    dev,
                    skip_slices=pre.ple_skip_slices_,
                    raw_to_tok=pre.token_maps(cfg.n_reg_tokens)[1],
                    gentle=cand == "masked_tabm_gentle",
                    sample_weight_tr=w_tr,
                    sample_weight_va=w_va,
                )
            elif cand in ("joint_jepa", "joint_jepa_skip"):
                obj, vl, pred_sync = fit_joint_jepa_tabm(
                    self.context_encoder_,
                    self.target_encoder_,
                    self.predictor_,
                    (X_tr_model, X_tr_ple, miss_tr),
                    y_tr,
                    (X_va_model, X_va_ple, miss_va),
                    y_va,
                    pre.task_type_,
                    n_classes,
                    cfg,
                    self.random_state,
                    dev,
                    skip_slices=pre.ple_skip_slices_,
                    raw_to_tok=pre.token_maps(cfg.n_reg_tokens)[1],
                    num_indices=pre.num_indices_,
                    cardinalities=pre.cardinalities_,
                    use_skip=(cand == "joint_jepa_skip"),
                    X_unlabeled_model=X_unlabeled_model,
                    sample_weight_tr=w_tr,
                    sample_weight_va=w_va,
                )
            elif cand == "frozen_mlp":
                obj, vl = fit_frozen_mlp(
                    emb_tr,
                    y_tr,
                    emb_va,
                    y_va,
                    pre.task_type_,
                    n_classes,
                    cfg,
                    self.random_state,
                    dev,
                    sample_weight_tr=w_tr,
                    sample_weight_va=w_va,
                )
            elif cand == "lp_ft":
                obj, vl = fit_lp_ft(
                    self.target_encoder_,
                    X_tr_model,
                    y_tr,
                    X_va_model,
                    y_va,
                    pre.task_type_,
                    n_classes,
                    cfg,
                    self.random_state,
                    dev,
                    emb_tr_cached=emb_tr,
                    emb_va_cached=emb_va,
                    sample_weight_tr=w_tr,
                    sample_weight_va=w_va,
                )
            elif cand == "lp_ft_skip":
                obj, vl = fit_lp_ft(
                    self.target_encoder_,
                    X_tr_model,
                    y_tr,
                    X_va_model,
                    y_va,
                    pre.task_type_,
                    n_classes,
                    cfg,
                    self.random_state,
                    dev,
                    X_tr_raw=X_tr_raw,
                    X_va_raw=X_va_raw,
                    emb_tr_cached=emb_tr,
                    emb_va_cached=emb_va,
                    sample_weight_tr=w_tr,
                    sample_weight_va=w_va,
                )
            elif cand == "hybrid_xgb":
                obj, vl = fit_hybrid_xgb(
                    emb_tr,
                    X_tr_raw,
                    y_tr,
                    emb_va,
                    X_va_raw,
                    y_va,
                    pre.task_type_,
                    n_classes,
                    self.random_state,
                    use_gpu=(dev.type == "cuda" and n_classes >= 20),
                    sample_weight_tr=w_tr,
                    sample_weight_va=w_va,
                )
            else:
                raise ValueError(
                    f"Unknown readout {cand!r}. Choose from 'auto', 'frozen_tabm', 'lp_ft_tabm', "
                    "'lp_ft_tabm_skip', 'masked_blend', 'masked_auto', 'masked_tabm', "
                    "'masked_tabm_gentle', 'joint_jepa', 'joint_jepa_skip', 'joint_jepa_auto', "
                    "'frozen_mlp', 'lp_ft', 'lp_ft_skip', 'hybrid_xgb'."
                )
            leaderboard[cand] = float(vl)
            if self.verbose:
                print(f"  [Readout] {cand:16s} | val_loss={vl:.5f}", flush=True)
            if vl < best_val:
                best_val = vl
                best_name = cand
                best_obj = obj
                best_pred_sync = pred_sync if cand in ("joint_jepa", "joint_jepa_skip") else None

        if cfg.readout == "masked_blend":
            best_obj, best_val = fit_masked_blend(
                best_obj,
                best_name,
                (X_tr_raw, miss_tr),
                y_tr,
                (X_va_model, X_va_raw, X_va_ple, miss_va),
                y_va,
                pre.task_type_,
                cfg,
                self.random_state,
                dev,
                ohe_slices=pre.ohe_slices_,
                sample_weight_tr=w_tr,
                sample_weight_va=w_va,
            )
            best_name = "masked_blend"
            leaderboard[best_name] = best_val
            if self.verbose:
                print(
                    f"  [Readout] {best_name:16s} | val_loss={best_val:.5f} "
                    f"({best_obj.weight:.2f} {best_obj.net_name} + {1 - best_obj.weight:.2f} xgb)",
                    flush=True,
                )

        self.readout_name_ = best_name
        self.readout_model_ = best_obj
        self.readout_val_loss_ = float(best_val)
        self.readout_leaderboard_ = leaderboard

        # Store synchronized TTA predictor & source-manifold moments WITHOUT mutating the
        # pure self-supervised backbone (`context_encoder_`, `target_encoder_`, `predictor_`)
        # so zero-label `ood_score()`, `column_diagnostics()`, `encode()`, and `clone_pretrained()`
        # retain their full unsupervised representation geometry.
        self.tta_predictor_: TabularJEPAPredictor | None = best_pred_sync

        active_enc = self._get_active_encoder()
        if active_enc is not None:
            tta_sub = X_tr_model[: min(len(X_tr_model), 20_000)]
            tta_emb = extract_embeddings(active_enc, tta_sub, device=dev)
            self.tta_tok_mu_ = tta_emb.mean(axis=0).astype(np.float32)
            self.tta_tok_std_ = tta_emb.std(axis=0).clip(min=1e-4).astype(np.float32)
        else:
            self.tta_tok_mu_ = self.tok_mu_.copy()
            self.tta_tok_std_ = self.tok_std_.copy()
        self._pre_adapt_enc_state_ = None

        # Post-hoc calibration (Temperature Scaling) & Split Conformal calibration on val set
        cal_miss = (
            miss_va
            if (best_name.startswith("masked_") or best_name.startswith("joint_jepa"))
            else np.zeros_like(X_va_model, dtype=bool)
        )
        va_raw, va_std, _ = self._predict_from_prepared(X_va_model, X_va_raw, X_va_ple, cal_miss)

        if pre.task_type_ == "regression":
            self.temperature_ = 1.0
            y_va_o = pre.inverse_transform_target(y_va)
            p_va_o = pre.inverse_transform_target(va_raw)
            if va_std is not None and bool(np.any(va_std > 1e-8)):
                sd_va_o = (va_std.astype(np.float64) * pre.y_std_).astype(np.float32)
                self.conformal_adaptive_ = True
                self.conformal_scores_ = compute_conformal_reg_scores(y_va_o, p_va_o, sd_va_o)
            else:
                self.conformal_adaptive_ = False
                self.conformal_scores_ = compute_conformal_reg_scores(y_va_o, p_va_o, None)
        else:
            va_probs = self._raw_to_probs(va_raw)
            if cfg.calibrate:
                self.temperature_ = fit_temperature_scaling(va_probs, y_va)
                va_probs_cal = apply_temperature(va_probs, self.temperature_)
            else:
                self.temperature_ = 1.0
                va_probs_cal = va_probs
            self.conformal_adaptive_ = False
            self.conformal_scores_ = compute_conformal_cls_scores(va_probs_cal, y_va)

        if self.compute_importances:
            self.feature_importances_ = self._compute_feature_importances(
                X_va_model=X_va_model,
                X_va_raw=X_va_raw,
                X_va_ple=X_va_ple,
                y_va=y_va,
                w_va=w_va,
            )
        else:
            self.feature_importances_ = None

    def _fit_core(
        self,
        X: Any,
        y: Any,
        sample_weight: Any | None = None,
        X_unlabeled: Any | None = None,
        eval_set: tuple[Any, Any] | None = None,
        reuse_pretrained: bool = False,
        _override_cfg: dict[str, Any] | None = None,
    ) -> "BaseTabJEPA":
        if reuse_pretrained and getattr(self, "is_pretrained_", False):
            return self.fit_head(X, y, sample_weight=sample_weight, eval_set=eval_set)
        if self.readout == "masked_blend":
            require_xgboost(self.readout)

        dev = _resolve_device(self.device)
        self.device_ = dev

        X_tr_obj, y_tr_orig, sw_tr, X_va_obj, y_va_orig, sw_va = self._split_train_val(
            X, np.asarray(y), sample_weight, eval_set
        )

        # Fit leak-free preprocessor strictly on X_train
        pre = TabularPreprocessor(cat_features=self.cat_features)
        pre.fit(X_tr_obj, y_tr_orig, task_type=self._task_hint)
        self.preprocessor_ = pre
        self.n_features_in_ = pre.n_features_in_
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(pre.feature_names_, dtype=object)
        if pre.classes_ is not None:
            self.classes_ = pre.classes_

        X_tr_jepa, X_tr_raw, miss_tr = pre.transform(X_tr_obj, use_oof=True)
        X_va_jepa, X_va_raw, miss_va = pre.transform(X_va_obj, use_oof=False)
        y_tr = pre.transform_target(y_tr_orig)
        y_va = pre.transform_target(y_va_orig)
        w_tr, w_va = self._resolve_sample_weights(y_tr_orig, y_va_orig, sw_tr, sw_va)

        if X_unlabeled is not None:
            X_unlab_jepa, _, miss_unlab = pre.transform(X_unlabeled)
            X_pretrain_jepa = np.concatenate([X_tr_jepa, X_unlab_jepa], axis=0)
            miss_frac = float(
                (miss_tr.sum() + miss_unlab.sum()) / max(1, miss_tr.size + miss_unlab.size)
            )
        else:
            X_pretrain_jepa = X_tr_jepa
            miss_frac = float(miss_tr.mean()) if miss_tr.size > 0 else 0.0

        X_num_slice = (
            X_pretrain_jepa[:, pre.num_indices_] if len(pre.num_indices_) > 0 else None
        )
        n_classes = len(pre.classes_) if pre.classes_ is not None else 1
        prof = profile_dataset(
            X_num=X_num_slice,
            n_samples=len(X_pretrain_jepa),
            n_features=pre.n_features_in_,
            n_cat=len(pre.cat_indices_),
            missing_fraction=miss_frac,
            task_type=pre.task_type_,
            n_classes=n_classes,
        )
        self.profile_ = prof

        cfg = resolve_config(prof, **self._build_resolve_kwargs(_override_cfg))
        self.config_ = cfg

        if dev.type == "cuda":
            torch.set_float32_matmul_precision(cfg.tf32_matmul_precision)

        if self.verbose:
            print(self.explain_config(fitted_only=False), flush=True)

        # Build model-space & PLE-skip views
        X_pretrain_model = pre.transform_for_model(X_pretrain_jepa, cfg.num_embedding)
        X_tr_model = pre.transform_for_model(X_tr_jepa, cfg.num_embedding)
        X_va_model = pre.transform_for_model(X_va_jepa, cfg.num_embedding)
        X_tr_ple = pre.transform_ple_skip(X_tr_jepa, X_tr_raw)
        X_va_ple = pre.transform_ple_skip(X_va_jepa, X_va_raw)

        # 1) Self-supervised pretraining on X_train (+ X_unlabeled)
        pt = pretrain_tabjepa(
            X_unlabeled_jepa=X_pretrain_model,
            num_indices=pre.num_indices_,
            cardinalities=pre.cardinalities_,
            cfg=cfg,
            seed=self.random_state,
            device=dev,
            verbose=self.verbose,
            ple_bins=pre.ple_bins_tuple(),
        )
        self.context_encoder_ = pt["context_encoder"]
        self.target_encoder_ = pt["target_encoder"]
        self.predictor_ = pt["predictor"]
        self.pretrain_history_ = pt["history"]
        self.pretrain_time_sec_ = pt["pretrain_time_sec"]
        self.used_streaming_ = bool(pt["used_streaming"])
        self.is_pretrained_ = True

        # 2) Extract clean EMA target_encoder embeddings for readout + latent imputation stats
        emb_tr = extract_embeddings(self.target_encoder_, X_tr_model, device=dev)
        emb_va = extract_embeddings(self.target_encoder_, X_va_model, device=dev)
        self.tok_mu_ = emb_tr.mean(axis=0).astype(np.float32)
        self.tok_std_ = emb_tr.std(axis=0).clip(min=1e-4).astype(np.float32)
        self._train_emb_cache_ = emb_tr

        # 3) Fit downstream readout, calibration, conformal scores, and feature importances
        X_unlab_model = (
            pre.transform_for_model(X_unlab_jepa, cfg.num_embedding)
            if X_unlabeled is not None
            else None
        )
        self._fit_readout_stage(
            X_tr_model=X_tr_model,
            X_tr_raw=X_tr_raw,
            X_tr_ple=X_tr_ple,
            emb_tr=emb_tr,
            y_tr=y_tr,
            w_tr=w_tr,
            X_va_model=X_va_model,
            X_va_raw=X_va_raw,
            X_va_ple=X_va_ple,
            emb_va=emb_va,
            y_va=y_va,
            w_va=w_va,
            n_classes=n_classes,
            miss_tr=miss_tr,
            miss_va=miss_va,
            X_unlabeled_model=X_unlab_model,
        )

        # 4) Calibrate zero-label JEPA-Loc OOD detector on clean training data
        self.ood_detector_ = JEPALocOODDetector(
            n_splits=cfg.ood_n_splits, seed=self.random_state
        ).fit(
            self.context_encoder_,
            self.target_encoder_,
            self.predictor_,
            X_pretrain_model,
            device=dev,
        )
        self.sparse_index_ = None
        return self

    def auto_tune(
        self,
        X: Any,
        y: Any,
        *,
        sample_weight: Any | None = None,
        X_unlabeled: Any | None = None,
        eval_set: tuple[Any, Any] | None = None,
        candidates: list[dict[str, Any]] | None = None,
        time_budget_sec: float | None = None,
    ) -> "BaseTabJEPA":
        """Search over curated TabJEPA pretraining configs on validation and retain the winner."""
        if candidates is None:
            candidates = [
                {"anti_collapse": "sigreg", "feature_suppression": "none"},
                {"anti_collapse": "sigreg", "feature_suppression": "care"},
                {"anti_collapse": "sadl", "feature_suppression": "none"},
                {"anti_collapse": "sadl", "feature_suppression": "care"},
            ]
        t0 = time.perf_counter()
        best_state: dict[str, Any] | None = None
        best_loss = float("inf")
        tune_log: list[dict[str, Any]] = []

        for idx, ov in enumerate(candidates):
            if idx > 0 and time_budget_sec is not None and (time.perf_counter() - t0) >= time_budget_sec:
                break
            trial = self.__class__(**self.get_params())
            trial._fit_core(
                X,
                y,
                sample_weight=sample_weight,
                X_unlabeled=X_unlabeled,
                eval_set=eval_set,
                _override_cfg=ov,
            )
            vl = trial.readout_val_loss_
            tune_log.append(
                {
                    "candidate": ov,
                    "readout": trial.readout_name_,
                    "val_loss": float(vl),
                }
            )
            if vl < best_loss:
                best_loss = vl
                best_state = {k: v for k, v in trial.__dict__.items() if k.endswith("_")}

        assert best_state is not None
        for k, v in best_state.items():
            setattr(self, k, v)
        self.auto_tune_history_ = tune_log
        return self

    # ---------------- Guards & Inference ----------------

    def _check_pretrained(self) -> None:
        if not getattr(self, "is_pretrained_", False):
            raise RuntimeError(
                f"{self.__class__.__name__} is not pretrained yet. Call pretrain() or fit() first."
            )

    def _check_fitted(self) -> None:
        if not hasattr(self, "readout_model_") or self.readout_model_ is None:
            raise RuntimeError(
                f"{self.__class__.__name__} has no fitted readout head. Call fit() or fit_head() first."
            )

    def _embed_for_inference(
        self, X_model: np.ndarray, miss_mask: np.ndarray, encoder: TabularJEPAEncoder
    ) -> np.ndarray:
        if self.device_.type == "cuda":
            torch.set_float32_matmul_precision(self.config_.tf32_matmul_precision)
        use_latent_imp = self.config_.missing_strategy == "latent" and bool(miss_mask.any())
        if use_latent_imp:
            _, raw_to_tok = self.preprocessor_.token_maps(self.config_.n_reg_tokens)
            return latent_impute_embeddings(
                ctx_enc=self.context_encoder_,
                tgt_enc=encoder,
                predictor=self.predictor_,
                X_jepa_imp=X_model,
                miss_raw_mask=miss_mask,
                raw_to_tok=raw_to_tok,
                tok_mu=self.tok_mu_,
                tok_std=self.tok_std_,
                device=self.device_,
            )
        return extract_embeddings(encoder, X_model, device=self.device_)

    @torch.inference_mode()
    def _predict_from_prepared(
        self,
        X_model: np.ndarray,
        X_raw: np.ndarray,
        X_ple: np.ndarray,
        miss_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Return `(pred_or_logits_or_probs, std_or_None, hl_gauss_probs_or_None)`."""
        if isinstance(self.readout_model_, TabMReadoutBundle):
            bundle = self.readout_model_
            if bundle.is_frozen:
                emb = self._embed_for_inference(X_model, miss_mask, self.target_encoder_)
                return predict_tabm_bundle(bundle, emb, self.device_)
            if isinstance(bundle.model, MissingAwareTabM):
                return predict_tabm_bundle(
                    bundle, X_model, self.device_, X_skip=X_ple, miss_mask=miss_mask
                )
            assert isinstance(bundle.model, FineTuneTabM)
            use_latent_imp = self.config_.missing_strategy == "latent" and bool(miss_mask.any())
            x_sk = X_ple if bundle.uses_ple_skip else None
            if use_latent_imp:
                emb = self._embed_for_inference(X_model, miss_mask, bundle.model.encoder)
                return predict_tabm_bundle(
                    bundle, emb, self.device_, X_skip=x_sk, from_embeddings=True
                )
            return predict_tabm_bundle(
                bundle, X_model, self.device_, X_skip=x_sk, from_embeddings=False
            )

        if isinstance(self.readout_model_, MaskedBlendReadout):
            return self.readout_model_.predict(X_model, X_raw, X_ple, miss_mask, self.device_)

        if self.readout_name_ == "hybrid_xgb":
            assert isinstance(self.readout_model_, HybridXGBReadout)
            emb = self._embed_for_inference(X_model, miss_mask, self.target_encoder_)
            if self.preprocessor_.task_type_ == "regression":
                return self.readout_model_.predict(emb, X_raw).astype(np.float32), None, None
            return self.readout_model_.predict_proba(emb, X_raw).astype(np.float32), None, None

        if self.readout_name_ == "frozen_mlp":
            assert isinstance(self.readout_model_, TabularMLP)
            emb = self._embed_for_inference(X_model, miss_mask, self.target_encoder_)
            self.readout_model_.eval().to(self.device_)
            outs = []
            for st in range(0, len(emb), 2048):
                xb = torch.from_numpy(emb[st : st + 2048]).to(self.device_)
                outs.append(self.readout_model_(xb).float().cpu().numpy())
            return np.concatenate(outs, axis=0), None, None

        # Legacy LP-FT or LP-FT+RawSkip (FineTuneTabJEPA)
        assert isinstance(self.readout_model_, FineTuneTabJEPA)
        self.readout_model_.eval().to(self.device_)
        use_latent_imp = self.config_.missing_strategy == "latent" and bool(miss_mask.any())
        if use_latent_imp:
            emb = self._embed_for_inference(X_model, miss_mask, self.readout_model_.encoder)
            outs = []
            for st in range(0, len(emb), 2048):
                zb = torch.from_numpy(emb[st : st + 2048]).to(self.device_)
                xb_r = (
                    torch.from_numpy(X_raw[st : st + 2048]).to(self.device_)
                    if self.readout_model_.raw_dim > 0
                    else None
                )
                outs.append(
                    self.readout_model_.forward_from_embeddings(zb, xb_r).float().cpu().numpy()
                )
            return np.concatenate(outs, axis=0), None, None

        outs = []
        for st in range(0, len(X_model), 1024):
            xb_j = torch.from_numpy(X_model[st : st + 1024]).to(self.device_)
            xb_r = (
                torch.from_numpy(X_raw[st : st + 1024]).to(self.device_)
                if self.readout_model_.raw_dim > 0
                else None
            )
            outs.append(self.readout_model_(xb_j, xb_r).float().cpu().numpy())
        return np.concatenate(outs, axis=0), None, None

    def _raw_to_probs(self, raw: np.ndarray) -> np.ndarray:
        """Convert readout output into uncalibrated class probabilities `[N, C]`."""
        if isinstance(self.readout_model_, (TabMReadoutBundle, MaskedBlendReadout)) or self.readout_name_ == "hybrid_xgb":
            return raw.astype(np.float32, copy=False)
        if self.preprocessor_.task_type_ == "binary":
            p1 = 1.0 / (1.0 + np.exp(-np.clip(raw.astype(np.float64), -40.0, 40.0)))
            return np.stack([1.0 - p1, p1], axis=1).astype(np.float32)
        shifted = raw.astype(np.float64) - raw.astype(np.float64).max(axis=1, keepdims=True)
        exps = np.exp(shifted)
        return (exps / exps.sum(axis=1, keepdims=True)).astype(np.float32)

    def _predict_full(self, X: Any) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        self._check_fitted()
        X_model, X_raw, X_ple, miss_mask = self._prepare_views(X)
        return self._predict_from_prepared(X_model, X_raw, X_ple, miss_mask)

    def _eval_loss_from_raw_preds(
        self, raw: np.ndarray, y_enc: np.ndarray, w: np.ndarray | None
    ) -> float:
        task = self.preprocessor_.task_type_
        weights = w.astype(np.float64) if w is not None else np.ones(len(y_enc), dtype=np.float64)
        denom = float(weights.sum()) if float(weights.sum()) > 1e-8 else 1.0

        if task == "regression":
            per_s = (raw.astype(np.float64) - y_enc.astype(np.float64)) ** 2
        else:
            probs = np.clip(self._raw_to_probs(raw).astype(np.float64), 1e-7, 1.0 - 1e-7)
            if task == "binary":
                p1 = probs[:, 1]
                yt = y_enc.astype(np.float64)
                per_s = -(yt * np.log(p1) + (1.0 - yt) * np.log(1.0 - p1))
            else:
                per_s = -np.log(probs[np.arange(len(y_enc)), y_enc.astype(np.int64)])
        return float(np.sum(per_s * weights) / denom)

    def _compute_feature_importances(
        self,
        X_va_model: np.ndarray,
        X_va_raw: np.ndarray,
        X_va_ple: np.ndarray,
        y_va: np.ndarray,
        w_va: np.ndarray | None,
    ) -> np.ndarray:
        """Fast batched validation permutation importance normalized to sum to 1.0."""
        D = self.n_features_in_
        if D == 0 or len(X_va_model) < 2:
            return np.full(D, 1.0 / max(1, D), dtype=np.float32)

        max_rows = 512 if D > 64 else 1024
        rng = np.random.default_rng(self.random_state + 99_991)
        if len(X_va_model) > max_rows:
            sel = rng.choice(len(X_va_model), size=max_rows, replace=False)
            Xj = X_va_model[sel]
            Xr = X_va_raw[sel]
            Xp = X_va_ple[sel]
            yv = y_va[sel]
            wv = w_va[sel] if w_va is not None else None
        else:
            Xj = X_va_model
            Xr = X_va_raw
            Xp = X_va_ple
            yv = y_va
            wv = w_va

        no_miss = np.zeros_like(Xj, dtype=bool)
        base_raw, _, _ = self._predict_from_prepared(Xj, Xr, Xp, no_miss)
        base_loss = self._eval_loss_from_raw_preds(base_raw, yv, wv)

        deltas = np.zeros(D, dtype=np.float64)
        Xj_work = Xj.copy()
        Xr_work = Xr.copy()
        Xp_work = Xp.copy()
        ohe_slices = self.preprocessor_.ohe_slices_
        ple_slices = self.preprocessor_.ple_skip_slices_

        for c in range(D):
            perm = rng.permutation(len(Xj))
            s, e = ohe_slices[c]
            ps, pe = ple_slices[c]
            Xj_work[:, c] = Xj[perm, c]
            Xr_work[:, s:e] = Xr[perm, s:e]
            Xp_work[:, ps:pe] = Xp[perm, ps:pe]

            p_raw, _, _ = self._predict_from_prepared(Xj_work, Xr_work, Xp_work, no_miss)
            p_loss = self._eval_loss_from_raw_preds(p_raw, yv, wv)
            deltas[c] = max(0.0, p_loss - base_loss)

            Xj_work[:, c] = Xj[:, c]
            Xr_work[:, s:e] = Xr[:, s:e]
            Xp_work[:, ps:pe] = Xp[:, ps:pe]

        total = float(deltas.sum())
        if total > 1e-12:
            return (deltas / total).astype(np.float32)
        return np.full(D, 1.0 / max(1, D), dtype=np.float32)

    # ---------------- Uncertainty, Superpower & Diagnostics Public API ----------------

    def predict_uncertainty(self, X: Any) -> np.ndarray:
        """Per-row predictive uncertainty (TabM/HL-Gauss std; falls back to `1 - max_prob` for MLP)."""
        raw, sd, _ = self._predict_full(X)
        if sd is not None:
            if self.preprocessor_.task_type_ == "regression":
                return (sd.astype(np.float64) * self.preprocessor_.y_std_).astype(np.float32)
            return sd.astype(np.float32)
        if self.preprocessor_.task_type_ == "regression":
            return np.zeros(len(raw), dtype=np.float32)
        probs = apply_temperature(self._raw_to_probs(raw), getattr(self, "temperature_", 1.0))
        return (1.0 - probs.max(axis=1)).astype(np.float32)

    def _get_active_encoder(self) -> TabularJEPAEncoder | None:
        """Return the encoder module actually invoked during inference for the fitted readout."""
        rm = getattr(self, "readout_model_", None)
        if isinstance(rm, TabMReadoutBundle):
            if rm.is_frozen:
                return self.target_encoder_
            if isinstance(rm.model, MissingAwareTabM):
                return rm.model.net.encoder
            if isinstance(rm.model, FineTuneTabM):
                return rm.model.encoder
        if isinstance(rm, MaskedBlendReadout):
            if isinstance(rm.net.model, MissingAwareTabM):
                return rm.net.model.net.encoder
        if isinstance(rm, FineTuneTabJEPA):
            return rm.encoder
        return getattr(self, "target_encoder_", None)

    def representation_health(self, X: Any) -> dict[str, float | bool]:
        """Compute amplitude-gated representation health (`dead_dims_pct`, `gated_rankme`)."""
        self._check_pretrained()
        X_jepa, _, _ = self.preprocessor_.transform(X)
        X_model = self.preprocessor_.transform_for_model(X_jepa, self.config_.num_embedding)
        enc = self._get_active_encoder() or self.target_encoder_
        emb = extract_embeddings(enc, X_model, device=self.device_)
        return compute_representation_health(emb)

    def adapt(
        self,
        X_unlabeled: Any,
        *,
        steps: int = 40,
        lr: float = 5e-4,
        batch_size: int = 256,
        scope: str = "early",
        jepa_weight: float = 1.0,
        align_weight: float = 1.0,
        anchor_weight: float = 0.05,
        sigreg_weight: float = 0.05,
        inplace: bool = True,
    ) -> "BaseTabJEPA":
        """Unsupervised JEPA Test-Time Adaptation (TTA) for calibration/sensor drift (zero shifted labels).

        Adapts the active encoder using the frozen JEPA world-model predictor + source latent
        moment alignment + weight anchor, keeping the readout head frozen. Works best on
        pure-encoder readouts (`joint_jepa`, `masked_tabm_gentle`, `lp_ft_tabm`, `frozen_tabm`).
        Intended for measurement/calibration drift, not subpopulation/label-shift extrapolation.
        Call `reset_adaptation()` to revert in-place changes, or pass `inplace=False` for a copy.
        """
        self._check_pretrained()
        target = self if inplace else copy.deepcopy(self)
        enc = target._get_active_encoder()
        if enc is None:
            raise RuntimeError("No active JEPA encoder found for test-time adaptation.")
        if getattr(target, "_pre_adapt_enc_state_", None) is None:
            target._pre_adapt_enc_state_ = copy.deepcopy(enc.state_dict())

        X_jepa, _, _ = target.preprocessor_.transform(X_unlabeled)
        X_model = target.preprocessor_.transform_for_model(X_jepa, target.config_.num_embedding)
        mu_src = getattr(target, "tta_tok_mu_", target.tok_mu_)
        std_src = getattr(target, "tta_tok_std_", target.tok_std_)

        tta_pred = getattr(target, "tta_predictor_", None) or target.predictor_
        target.tta_stats_ = adapt_jepa_tta(
            encoder=enc,
            predictor=tta_pred,
            X_shift_model=X_model,
            tok_mu_src=mu_src,
            tok_std_src=std_src,
            device=target.device_,
            steps=steps,
            lr=lr,
            batch_size=batch_size,
            scope=scope,
            jepa_weight=jepa_weight,
            align_weight=align_weight,
            anchor_weight=anchor_weight,
            sigreg_weight=sigreg_weight,
            seed=target.random_state,
        )
        return target

    def reset_adaptation(self) -> "BaseTabJEPA":
        """Revert encoder weights changed by `.adapt(..., inplace=True)`."""
        state = getattr(self, "_pre_adapt_enc_state_", None)
        enc = self._get_active_encoder()
        if state is not None and enc is not None:
            enc.load_state_dict(state)
            self._pre_adapt_enc_state_ = None
        return self

    def ood_score(self, X: Any, two_sided: bool = False) -> np.ndarray:
        """Zero-label OOD / corruption anomaly score (JEPA-Loc, higher = more anomalous)."""
        self._check_pretrained()
        X_jepa, _, _ = self.preprocessor_.transform(X)
        X_model = self.preprocessor_.transform_for_model(X_jepa, self.config_.num_embedding)
        return self.ood_detector_.score(
            self.context_encoder_,
            self.target_encoder_,
            self.predictor_,
            X_model,
            device=self.device_,
            two_sided=two_sided,
        )

    def column_diagnostics(self, X: Any, n_splits: int = 8) -> list[dict[str, Any]]:
        """Zero-label per-column JEPA structural predictability diagnostics (+ importance if fitted)."""
        self._check_pretrained()
        X_jepa, _, miss_mask = self.preprocessor_.transform(X)
        X_model = self.preprocessor_.transform_for_model(X_jepa, self.config_.num_embedding)
        _, raw_to_tok = self.preprocessor_.token_maps(self.config_.n_reg_tokens)
        return compute_column_diagnostics(
            ctx_enc=self.context_encoder_,
            tgt_enc=self.target_encoder_,
            predictor=self.predictor_,
            X_jepa=X_model,
            miss_mask=miss_mask,
            feature_names=self.preprocessor_.feature_names_,
            cat_indices=self.preprocessor_.cat_indices_,
            raw_to_tok=raw_to_tok,
            device=self.device_,
            importances=getattr(self, "feature_importances_", None),
            n_splits=n_splits,
            seed=self.random_state,
        )

    def fit_sparse_index(
        self,
        X: Any | None = None,
        *,
        code_dim: int | None = None,
        target_sparsity: float | None = None,
        epochs: int | None = None,
    ) -> "BaseTabJEPA":
        """Train an unsupervised S²-JEPA self-sparsifying code projector & CSR search gallery."""
        self._check_pretrained()
        if X is not None:
            X_jepa, _, miss = self.preprocessor_.transform(X)
            X_model = self.preprocessor_.transform_for_model(X_jepa, self.config_.num_embedding)
            emb = self._embed_for_inference(X_model, miss, self.target_encoder_)
        else:
            if not hasattr(self, "_train_emb_cache_") or self._train_emb_cache_ is None:
                raise ValueError("Pass gallery data X to fit_sparse_index(X) after load_model().")
            emb = self._train_emb_cache_

        idx = S2SparseIndex(
            code_dim=code_dim or self.config_.sparse_code_dim,
            target_sparsity=target_sparsity or self.config_.sparse_target_sparsity,
            epochs=epochs or self.config_.sparse_epochs,
            seed=self.random_state,
        ).fit(emb, device=self.device_)
        self.sparse_index_ = idx
        return self

    def encode(
        self,
        X: Any,
        *,
        pooling: str = "mean_std",
        sparse: bool = False,
        as_csr: bool = False,
    ) -> np.ndarray | sp.csr_matrix:
        """Return dense (`mean_std`, `tokens`, `flat`) or S²-JEPA sparse embeddings."""
        self._check_pretrained()
        X_jepa, _, miss = self.preprocessor_.transform(X)
        X_model = self.preprocessor_.transform_for_model(X_jepa, self.config_.num_embedding)
        emb = self._embed_for_inference(X_model, miss, self.target_encoder_)
        if sparse:
            if self.sparse_index_ is None:
                self.fit_sparse_index()
            assert self.sparse_index_ is not None
            return self.sparse_index_.encode(emb, device=self.device_, as_csr=as_csr)
        if pooling == "tokens":
            return emb
        if pooling == "flat":
            return emb.reshape(len(emb), -1)
        if pooling == "mean_std":
            return np.concatenate([emb.mean(axis=1), emb.std(axis=1)], axis=1).astype(np.float32)
        if pooling == "mean":
            return emb.mean(axis=1).astype(np.float32)
        raise ValueError(
            f"Unknown pooling {pooling!r}. Choose 'mean_std', 'mean', 'tokens', or 'flat'."
        )

    def search(self, X_query: Any, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Exact cosine similarity search against the S²-JEPA sparse gallery."""
        self._check_pretrained()
        if self.sparse_index_ is None:
            self.fit_sparse_index()
        assert self.sparse_index_ is not None
        X_jepa, _, miss = self.preprocessor_.transform(X_query)
        X_model = self.preprocessor_.transform_for_model(X_jepa, self.config_.num_embedding)
        emb_q = self._embed_for_inference(X_model, miss, self.target_encoder_)
        return self.sparse_index_.search(emb_q, device=self.device_, k=k)

    def explain_config(self, fitted_only: bool = True) -> str:
        """Return a human-readable summary of dataset profile, auto rules, and readout scores."""
        if fitted_only:
            self._check_pretrained()
        p = self.profile_
        c = self.config_
        lines = [
            f"TabJEPA Configuration ({self.__class__.__name__})",
            f"  Dataset   : N={p.n_samples}, D={p.n_features} ({p.n_num} num, {p.n_cat} cat), "
            f"task={p.task_type} (K={p.n_classes}), zero_frac={p.zero_fraction:.2f}",
            f"  Encoder   : d={c.d_model}, L={c.n_layers}, H={c.n_heads}, num_emb='{c.num_embedding}' | "
            f"T/d={p.td_ratio(c.d_model, c.n_reg_tokens):.2f}",
            f"  Objective : {c.target_loss} | visible_weight={c.visible_weight} | "
            f"anti_collapse={c.anti_collapse} (no_dropout={c.use_no_dropout_reg}) | "
            f"mask={c.mask_strategy} | feature_suppression={c.feature_suppression}",
            f"  Missing   : strategy={c.missing_strategy} | TF32={c.tf32_matmul_precision} | "
            f"class_weight={self.class_weight} | calibrate={c.calibrate}",
        ]
        if getattr(self, "readout_name_", None) is not None:
            lb = ", ".join(f"{k}={v:.4f}" for k, v in self.readout_leaderboard_.items())
            extra = (
                f", reg_loss='{c.regression_loss}'"
                if p.task_type == "regression"
                else f", T={getattr(self, 'temperature_', 1.0):.3f}"
            )
            if isinstance(self.readout_model_, MaskedBlendReadout):
                ro = self.readout_model_
                extra += f", {ro.weight:.2f} {ro.net_name} + {1 - ro.weight:.2f} xgb"
            lines.append(
                f"  Readout   : selected='{self.readout_name_}' (val_loss={self.readout_val_loss_:.4f}{extra}) [{lb}]"
            )
        if c.rationale:
            lines.append("  Auto rationale:")
            for note in c.rationale:
                lines.append(f"    - {note}")
        return "\n".join(lines)

    # ---------------- Serialization (format_version=3, backwards-compatible with v2) ----------------

    def save_model(self, path: str | Path) -> Path:
        """Save full (or pretrained-only) TabJEPA model to disk."""
        self._check_pretrained()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        hl_gauss_meta: dict[str, Any] | None = None
        blend = self.readout_model_ if isinstance(self.readout_model_, MaskedBlendReadout) else None
        tabm = blend.net if blend is not None else self.readout_model_
        if self.readout_name_ is None or self.readout_model_ is None:
            readout_payload: Any = None
        elif isinstance(tabm, TabMReadoutBundle):
            readout_payload = {k: v.cpu() for k, v in tabm.model.state_dict().items()}
            if tabm.hl_gauss is not None:
                h = tabm.hl_gauss
                hl_gauss_meta = {
                    "y_min": h.y_min_orig,
                    "y_max": h.y_max_orig,
                    "n_bins": h.n_bins,
                    "sigma_ratio": h.sigma_ratio,
                }
        elif self.readout_name_ == "hybrid_xgb":
            readout_payload = self.readout_model_
        else:
            readout_payload = {
                k: v.cpu() for k, v in self.readout_model_.state_dict().items()
            }

        blob = {
            "format_version": 3,
            "estimator_class": self.__class__.__name__,
            "init_params": self.get_params(),
            "preprocessor": self.preprocessor_.state_dict(),
            "feature_names_in": (
                self.feature_names_in_.tolist() if hasattr(self, "feature_names_in_") else None
            ),
            "profile": self.profile_.__dict__,
            "config": self.config_.to_dict(),
            "predictor_is_variational": isinstance(self.predictor_, VarTJEPAPredictor),
            "context_encoder": {k: v.cpu() for k, v in self.context_encoder_.state_dict().items()},
            "target_encoder": {k: v.cpu() for k, v in self.target_encoder_.state_dict().items()},
            "predictor": {k: v.cpu() for k, v in self.predictor_.state_dict().items()},
            "tta_predictor": (
                {k: v.cpu() for k, v in self.tta_predictor_.state_dict().items()}
                if getattr(self, "tta_predictor_", None) is not None
                else None
            ),
            "tok_mu": self.tok_mu_,
            "tok_std": self.tok_std_,
            "tta_tok_mu": getattr(self, "tta_tok_mu_", self.tok_mu_),
            "tta_tok_std": getattr(self, "tta_tok_std_", self.tok_std_),
            "readout_name": self.readout_name_,
            "readout_val_loss": self.readout_val_loss_,
            "readout_leaderboard": self.readout_leaderboard_,
            "readout_payload": readout_payload,
            "hl_gauss_meta": hl_gauss_meta,
            "blend_meta": (
                {
                    "net_name": blend.net_name,
                    "weight": blend.weight,
                    "xgb": bytes(
                        blend.xgb_model.get_booster()[: blend.xgb_model.best_iteration + 1].save_raw()
                    ),
                }
                if blend is not None
                else None
            ),
            "temperature": float(getattr(self, "temperature_", 1.0)),
            "conformal_scores": getattr(self, "conformal_scores_", None),
            "conformal_adaptive": bool(getattr(self, "conformal_adaptive_", False)),
            "feature_importances": self.feature_importances_,
            "ood_detector": self.ood_detector_.state_dict(),
            "sparse_index": self.sparse_index_.state_dict() if self.sparse_index_ is not None else None,
            "pretrain_time_sec": self.pretrain_time_sec_,
            "used_streaming": getattr(self, "used_streaming_", False),
        }
        torch.save(blob, out_path)
        return out_path

    @classmethod
    def load_model(cls, path: str | Path, device: str = "auto") -> "BaseTabJEPA":
        """Load a saved `.tjepa` model file, restoring exact precision parity across versions."""
        dev = _resolve_device(device)
        blob = torch.load(path, map_location=dev, weights_only=False)
        params = dict(blob["init_params"])
        params["device"] = str(dev)
        est = cls(**params)
        est.device_ = dev
        est.preprocessor_ = TabularPreprocessor.from_state_dict(blob["preprocessor"])
        est.n_features_in_ = est.preprocessor_.n_features_in_
        if blob.get("feature_names_in") is not None:
            est.feature_names_in_ = np.asarray(blob["feature_names_in"], dtype=object)
        if est.preprocessor_.classes_ is not None:
            est.classes_ = est.preprocessor_.classes_
        est.profile_ = DatasetProfile(**blob["profile"])

        cfg_dict = dict(blob["config"])
        cfg_dict.setdefault("vram_stream_threshold_mb", 256.0)
        cfg_dict.setdefault("num_embedding", "linear")
        cfg_dict.setdefault("ple_n_bins", 32)
        cfg_dict.setdefault("plr_n_frequencies", 16)
        cfg_dict.setdefault("plr_freq_sigma", 0.1)
        cfg_dict.setdefault("sigreg_weight", 0.5)
        cfg_dict.setdefault("sigreg_num_proj", 256)
        cfg_dict.setdefault("tabm_k", 16)
        cfg_dict.setdefault("tabm_layers", 3)
        cfg_dict.setdefault("tabm_lr", 2e-3)
        cfg_dict.setdefault("tabm_weight_decay", 3e-4)
        cfg_dict.setdefault("regression_loss", "mse")
        cfg_dict.setdefault("hl_gauss_bins", 51)
        cfg_dict.setdefault("hl_gauss_sigma_ratio", 0.75)
        cfg_dict.setdefault("calibrate", False)
        cfg_dict.setdefault("mask_strategy", "uniform")
        cfg_dict.setdefault("corr_block_size", 3)
        cfg_dict.setdefault("corr_block_prob", 0.75)
        cfg_dict.setdefault("use_no_dropout_reg", False)
        cfg_dict.setdefault("jepa_cotrain_weight", 0.15)
        cfg_dict.setdefault("jepa_cotrain_reg_weight", 0.10)
        cfg_dict.setdefault("jepa_cotrain_enc_lr", 1.5e-4)
        cfg_dict.setdefault("jepa_cotrain_pred_lr", 3e-4)
        cfg_dict.setdefault("jepa_cotrain_head_lr", 3e-3)
        cfg_dict.setdefault("jepa_cotrain_num_preds", 2)
        est.config_ = ResolvedConfig(**cfg_dict)

        if dev.type == "cuda":
            torch.set_float32_matmul_precision(est.config_.tf32_matmul_precision)

        c = est.config_
        pre = est.preprocessor_
        ple_bins = pre.ple_bins_tuple()

        def _make_enc() -> TabularJEPAEncoder:
            return TabularJEPAEncoder(
                num_indices=pre.num_indices_,
                cardinalities=pre.cardinalities_,
                d_model=c.d_model,
                n_layers=c.n_layers,
                n_heads=c.n_heads,
                dim_feedforward=c.dim_feedforward,
                dropout=c.dropout,
                n_reg_tokens=c.n_reg_tokens,
                num_embedding=c.num_embedding,
                ple_bins=ple_bins,
                plr_n_frequencies=c.plr_n_frequencies,
                plr_freq_sigma=c.plr_freq_sigma,
            ).to(dev)

        ctx_enc = _make_enc()
        ctx_enc.load_state_dict(blob["context_encoder"])
        ctx_enc.eval()

        tgt_enc = _make_enc()
        tgt_enc.load_state_dict(blob["target_encoder"])
        tgt_enc.eval()

        pred_cls: type[TabularJEPAPredictor] = (
            VarTJEPAPredictor if blob.get("predictor_is_variational", False) else TabularJEPAPredictor
        )
        pred = pred_cls(
            n_tokens=ctx_enc.n_tokens,
            d_model=c.d_model,
            pred_dim=c.pred_dim,
            n_layers=c.pred_layers,
            n_heads=c.pred_heads,
            dim_feedforward=c.pred_ff_dim,
            dropout=c.pred_dropout,
        ).to(dev)
        pred.load_state_dict(blob["predictor"])
        pred.eval()

        est.context_encoder_ = ctx_enc
        est.target_encoder_ = tgt_enc
        est.predictor_ = pred
        if blob.get("tta_predictor") is not None:
            tta_pred = pred_cls(
                n_tokens=ctx_enc.n_tokens,
                d_model=c.d_model,
                pred_dim=c.pred_dim,
                n_layers=c.pred_layers,
                n_heads=c.pred_heads,
                dim_feedforward=c.pred_ff_dim,
                dropout=c.pred_dropout,
            ).to(dev)
            tta_pred.load_state_dict(blob["tta_predictor"])
            tta_pred.eval()
            est.tta_predictor_ = tta_pred
        else:
            est.tta_predictor_ = None
        est.tok_mu_ = blob["tok_mu"]
        est.tok_std_ = blob["tok_std"]
        est.tta_tok_mu_ = blob.get("tta_tok_mu", blob["tok_mu"])
        est.tta_tok_std_ = blob.get("tta_tok_std", blob["tok_std"])
        est._pre_adapt_enc_state_ = None
        est.is_pretrained_ = True
        est.pretrain_history_ = []
        est.readout_name_ = blob["readout_name"]
        est.readout_val_loss_ = float(blob["readout_val_loss"])
        est.readout_leaderboard_ = dict(blob["readout_leaderboard"])
        est.pretrain_time_sec_ = float(blob.get("pretrain_time_sec", 0.0))
        est.used_streaming_ = bool(blob.get("used_streaming", False))
        est.feature_importances_ = blob.get("feature_importances")
        est.temperature_ = float(blob.get("temperature", 1.0))
        est.conformal_scores_ = blob.get("conformal_scores")
        est.conformal_adaptive_ = bool(blob.get("conformal_adaptive", False))

        n_classes = len(pre.classes_) if pre.classes_ is not None else 1
        hl_meta = blob.get("hl_gauss_meta")
        hl_gauss: HLGaussCodec | None = None
        if hl_meta is not None:
            hl_gauss = HLGaussCodec(
                y_min=hl_meta["y_min"],
                y_max=hl_meta["y_max"],
                n_bins=hl_meta["n_bins"],
                sigma_ratio=hl_meta["sigma_ratio"],
            ).to(dev)

        blend_meta = blob.get("blend_meta")
        net_name = blend_meta["net_name"] if blend_meta is not None else est.readout_name_
        if est.readout_name_ is None or blob["readout_payload"] is None:
            est.readout_model_ = None
        elif est.readout_name_ == "hybrid_xgb":
            est.readout_model_ = blob["readout_payload"]
        elif net_name in (
            "frozen_tabm",
            "lp_ft_tabm",
            "lp_ft_tabm_skip",
            "masked_tabm",
            "masked_tabm_gentle",
            "joint_jepa",
            "joint_jepa_skip",
        ):
            out_dim = (
                hl_gauss.n_bins
                if hl_gauss is not None
                else (n_classes if pre.task_type_ == "multiclass" else 1)
            )
            if est.readout_name_ == "frozen_tabm":
                tm: TabMHead | FineTuneTabM = TabMHead(
                    input_shape=(tgt_enc.n_tokens, tgt_enc.d_model),
                    out_dim=out_dim,
                    k=c.tabm_k,
                    hidden_dim=c.mlp_hidden,
                    n_hidden=c.tabm_layers,
                    dropout=c.mlp_dropout,
                ).to(dev)
                tm.load_state_dict(blob["readout_payload"])
                tm.eval()
                est.readout_model_ = TabMReadoutBundle(
                    model=tm,
                    hl_gauss=hl_gauss,
                    task_type=pre.task_type_,
                    n_classes=n_classes,
                    is_frozen=True,
                    uses_ple_skip=False,
                )
            elif net_name.startswith("masked_tabm") or net_name.startswith("joint_jepa"):
                ma_tm = MissingAwareTabM(
                    _make_enc(),
                    out_dim,
                    pre.ple_skip_slices_,
                    pre.token_maps(c.n_reg_tokens)[1],
                    k=c.tabm_k,
                    hidden_dim=c.mlp_hidden,
                    n_hidden=c.tabm_layers,
                    dropout=c.mlp_dropout,
                    use_skip=net_name in ("masked_tabm", "joint_jepa_skip"),
                ).to(dev)
                ma_tm.load_state_dict(blob["readout_payload"])
                est.readout_model_ = TabMReadoutBundle(
                    model=ma_tm.eval(),
                    hl_gauss=hl_gauss,
                    task_type=pre.task_type_,
                    n_classes=n_classes,
                    is_frozen=False,
                    uses_ple_skip=True,
                )
                if blend_meta is not None:
                    require_xgboost("masked_blend")
                    from xgboost import XGBClassifier, XGBRegressor

                    xgb = (XGBRegressor if pre.task_type_ == "regression" else XGBClassifier)(device="cpu")
                    xgb.load_model(bytearray(blend_meta["xgb"]))
                    est.readout_model_ = MaskedBlendReadout(
                        net=est.readout_model_,
                        net_name=net_name,
                        xgb_model=xgb,
                        weight=float(blend_meta["weight"]),
                        ohe_slices=pre.ohe_slices_,
                    )
            else:
                use_skip = est.readout_name_ == "lp_ft_tabm_skip"
                ft_tm = FineTuneTabM(
                    encoder=_make_enc(),
                    out_dim=out_dim,
                    k=c.tabm_k,
                    hidden_dim=c.mlp_hidden,
                    n_hidden=c.tabm_layers,
                    dropout=c.mlp_dropout,
                    skip_dim=pre.ple_skip_dim_ if use_skip else 0,
                ).to(dev)
                ft_tm.load_state_dict(blob["readout_payload"])
                ft_tm.eval()
                est.readout_model_ = TabMReadoutBundle(
                    model=ft_tm,
                    hl_gauss=hl_gauss,
                    task_type=pre.task_type_,
                    n_classes=n_classes,
                    is_frozen=False,
                    uses_ple_skip=use_skip,
                )
        elif est.readout_name_ == "frozen_mlp":
            out_dim = n_classes if pre.task_type_ == "multiclass" else 1
            mlp = TabularMLP(
                input_shape=(tgt_enc.n_tokens, tgt_enc.d_model),
                out_dim=out_dim,
                hidden_dim=c.mlp_hidden,
                n_hidden=c.mlp_layers,
                dropout=c.mlp_dropout,
            ).to(dev)
            mlp.load_state_dict(blob["readout_payload"])
            mlp.eval()
            est.readout_model_ = mlp
        else:
            out_dim = n_classes if pre.task_type_ == "multiclass" else 1
            raw_dim = pre.raw_dim_ if est.readout_name_ == "lp_ft_skip" else 0
            ft = FineTuneTabJEPA(
                encoder=_make_enc(),
                out_dim=out_dim,
                hidden_dim=c.mlp_hidden,
                n_hidden=c.mlp_layers,
                dropout=c.mlp_dropout,
                raw_dim=raw_dim,
            ).to(dev)
            ft.load_state_dict(blob["readout_payload"])
            ft.eval()
            est.readout_model_ = ft

        est.ood_detector_ = JEPALocOODDetector.from_state_dict(blob["ood_detector"])
        est.sparse_index_ = (
            S2SparseIndex.from_state_dict(blob["sparse_index"])
            if blob["sparse_index"] is not None
            else None
        )
        est._train_emb_cache_ = None
        return est


class TabJEPAClassifier(ClassifierMixin, BaseTabJEPA):
    """Scikit-learn / XGBoost-style classifier powered by TabJEPA."""

    _task_hint = "binary"

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any | None = None,
        *,
        X_unlabeled: Any | None = None,
        eval_set: tuple[Any, Any] | None = None,
        reuse_pretrained: bool = False,
    ) -> "TabJEPAClassifier":
        self._fit_core(
            X,
            y,
            sample_weight=sample_weight,
            X_unlabeled=X_unlabeled,
            eval_set=eval_set,
            reuse_pretrained=reuse_pretrained,
        )
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        raw, _, _ = self._predict_full(X)
        probs = self._raw_to_probs(raw)
        return apply_temperature(probs, getattr(self, "temperature_", 1.0))

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.preprocessor_.inverse_transform_target(idx)

    def predict_set(self, X: Any, alpha: float = 0.10) -> list[np.ndarray]:
        """Split Conformal (LAC) prediction sets with finite-sample `1 - alpha` coverage guarantee."""
        self._check_fitted()
        if self.conformal_scores_ is None:
            raise RuntimeError("Conformal calibration scores are unavailable on this checkpoint.")
        probs = self.predict_proba(X)
        q = conformal_quantile(self.conformal_scores_, alpha=alpha)
        thresh = 1.0 - q
        classes = self.classes_
        sets: list[np.ndarray] = []
        for row in probs:
            sel = np.where(row >= thresh)[0]
            if sel.size == 0:
                sel = np.array([int(np.argmax(row))], dtype=np.int64)
            else:
                sel = sel[np.argsort(-row[sel])]
            sets.append(classes[sel])
        return sets


class TabJEPARegressor(RegressorMixin, BaseTabJEPA):
    """Scikit-learn / XGBoost-style regressor powered by TabJEPA + HL-Gauss."""

    _task_hint = "regression"

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any | None = None,
        *,
        X_unlabeled: Any | None = None,
        eval_set: tuple[Any, Any] | None = None,
        reuse_pretrained: bool = False,
    ) -> "TabJEPARegressor":
        self._fit_core(
            X,
            y,
            sample_weight=sample_weight,
            X_unlabeled=X_unlabeled,
            eval_set=eval_set,
            reuse_pretrained=reuse_pretrained,
        )
        return self

    def predict(self, X: Any, return_std: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        raw, sd, _ = self._predict_full(X)
        y_pred = self.preprocessor_.inverse_transform_target(raw)
        if not return_std:
            return y_pred
        if sd is not None:
            y_std = (sd.astype(np.float64) * self.preprocessor_.y_std_).astype(np.float32)
        else:
            y_std = np.zeros_like(y_pred, dtype=np.float32)
        return y_pred, y_std

    def predict_quantiles(
        self, X: Any, quantiles: tuple[float, ...] | list[float] = (0.05, 0.50, 0.95)
    ) -> np.ndarray:
        """Predict conditional target quantiles `[N, len(quantiles)]` in original target units."""
        raw, sd, hl_probs = self._predict_full(X)
        q_list = [float(q) for q in quantiles]
        ro = self.readout_model_
        codec = ro.net.hl_gauss if isinstance(ro, MaskedBlendReadout) else getattr(ro, "hl_gauss", None)
        if hl_probs is not None and codec is not None:
            hp_t = torch.from_numpy(hl_probs).to(self.device_)
            qs_scaled = codec.probs_to_quantiles(hp_t, q_list).cpu().numpy()
            if isinstance(ro, MaskedBlendReadout):  # keep the network's shape, centred on the blended mean
                qs_scaled = qs_scaled + (raw - codec.probs_to_mean_std(hp_t)[0].cpu().numpy())[:, None]
            return (qs_scaled.astype(np.float64) * self.preprocessor_.y_std_ + self.preprocessor_.y_mean_).astype(
                np.float32
            )
        # Gaussian fallback when MSE regression head is selected
        y_pred = self.preprocessor_.inverse_transform_target(raw).astype(np.float64)
        y_std = (
            sd.astype(np.float64) * self.preprocessor_.y_std_
            if sd is not None
            else np.zeros_like(y_pred)
        )
        zs = np.asarray([float(norm.ppf(min(max(q, 1e-6), 1.0 - 1e-6))) for q in q_list])
        return (y_pred[:, None] + y_std[:, None] * zs[None, :]).astype(np.float32)

    def predict_interval(
        self, X: Any, alpha: float = 0.10
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Adaptive Split Conformal prediction intervals `(y_pred, lower, upper)` at `1 - alpha` coverage."""
        self._check_fitted()
        if self.conformal_scores_ is None:
            raise RuntimeError("Conformal calibration scores are unavailable on this checkpoint.")
        y_pred, y_std = self.predict(X, return_std=True)
        q = conformal_quantile(self.conformal_scores_, alpha=alpha)
        if self.conformal_adaptive_:
            half = (q * np.maximum(y_std.astype(np.float64), 1e-4)).astype(np.float32)
        else:
            half = np.full_like(y_pred, q, dtype=np.float32)
        return y_pred, (y_pred - half).astype(np.float32), (y_pred + half).astype(np.float32)
