"""Scikit-learn / XGBoost-style Multimodal Tabular + Vision JEPA estimators.

Provides `TabJEPAMultimodalClassifier` and `TabJEPAMultimodalRegressor`, powered by the
unified Cross-Modal JEPA architecture:
  - Frozen multi-layer `8x8` vision extraction (`dinov2`, `dinov3`, `rad-dino`, `siglip2`, or
    precomputed visual token arrays with zero vision dependencies)
  - Live `AC-JEPA` + `V-JEPA 2.1` Deep+Dense `SALT` cross-modal co-training + `15%` ModDrop
  - Tabular-Conditioned Fine `8x8` Spatial Cross-Attention + `M3-JEPA` modality gates + `TabMHead`
  - MNAR-guarded `<25%` `Vis -> Tab` imputation & ModDrop-calibrated `Tab -> Vis` SALT imputation
  - Dedicated untouched pure-unsupervised `V-JEPA 2.1 + SALT` snapshot for Zero-Label Cross-Modal OOD
  - `CARAT` / `SuMi` reliability-gated selective zero-label visual TTA (`adapt()` / `reset_adaptation()`)
  - Post-hoc Temperature Scaling, TabM epistemic uncertainty, and Split Conformal (`predict_set` / `predict_interval`)
"""

from __future__ import annotations

import copy
import math
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import train_test_split

from tabjepa.multimodal import (
    MultimodalJEPAEncoder,
    MultimodalJEPAPredictor,
    MultimodalTabMNet,
    adapt_multimodal_tta,
    compute_cross_modal_ood_errors,
    compute_multimodal_health,
    compute_vjepa21_salt_loss,
    fit_visual_orthonormal_anchor,
    pool_fine_to_coarse,
    pretrain_multimodal_ood_backbone,
)
from tabjepa.preprocess import TabularPreprocessor, _is_dataframe
from tabjepa.sadl import VISRegularizer
from tabjepa.superpowers import (
    apply_temperature,
    compute_conformal_cls_scores,
    compute_conformal_reg_scores,
    conformal_quantile,
    fit_temperature_scaling,
)
from tabjepa.vision import (
    VisionFeatureExtractor,
    is_precomputed_visual_array,
    normalize_precomputed_tokens,
    resolve_backbone_spec,
)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _concat_tabular(X_a: Any, X_b: Any) -> Any:
    if _is_dataframe(X_a) and _is_dataframe(X_b):
        import pandas as pd

        return pd.concat([X_a, X_b], axis=0, ignore_index=True)
    return np.concatenate([np.asarray(X_a), np.asarray(X_b)], axis=0)


def _slice_rows(X: Any, idx: np.ndarray) -> Any:
    if hasattr(X, "iloc"):
        return X.iloc[idx]
    if isinstance(X, np.ndarray):
        return X[idx]
    if isinstance(X, torch.Tensor):
        return X[idx]
    return [X[int(i)] for i in idx]


def _extract_image_col_values(series_vals: list[Any]) -> Any:
    """Convert a DataFrame `image_col` to a stacked numeric array if entries are vectors, else list."""
    non_null = [v for v in series_vals if isinstance(v, (np.ndarray, torch.Tensor))]
    if non_null and len(non_null) == len(series_vals):
        first = non_null[0]
        arr0 = first.detach().cpu().numpy() if isinstance(first, torch.Tensor) else np.asarray(first)
        if np.issubdtype(arr0.dtype, np.number) and arr0.ndim in (1, 2):
            return np.stack(
                [
                    (v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v))
                    for v in series_vals
                ],
                axis=0,
            )
    return series_vals


class BaseTabJEPAMultimodal(BaseEstimator):
    """Base scikit-learn compatible estimator for Multimodal Tabular + Vision JEPA."""

    _task_hint: str = "classification"

    def __init__(
        self,
        *,
        image_col: str | None = None,
        vision_backbone: str = "dinov2",
        image_root: str | Path | None = None,
        vision_grid_size: int = 8,
        vision_batch_size: int = 64,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        n_fuse_tokens: int = 4,
        tabm_k: int = 16,
        hidden_dim: int = 256,
        ple_n_bins: int = 16,
        modality_dropout: float = 0.15,
        jepa_weight: float | str = "auto",
        dense_vis_weight: float = 0.20,
        deep_mid_weight: float = 0.25,
        epochs: int | str = "auto",
        batch_size: int | str = "auto",
        lr: float = 1.5e-3,
        encoder_lr: float | str = "auto",
        patience: int | str = "auto",
        val_fraction: float = 0.15,
        enable_ood: bool = False,
        ood_epochs: int = 25,
        calibrate: bool = True,
        class_weight: str | dict[Any, float] | None = None,
        cat_features: list[int | str] | None = None,
        use_amp_bf16: bool = True,
        device: str = "auto",
        random_state: int = 42,
        verbose: bool = False,
    ) -> None:
        self.image_col = image_col
        self.vision_backbone = vision_backbone
        self.image_root = image_root
        self.vision_grid_size = vision_grid_size
        self.vision_batch_size = vision_batch_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_fuse_tokens = n_fuse_tokens
        self.tabm_k = tabm_k
        self.hidden_dim = hidden_dim
        self.ple_n_bins = ple_n_bins
        self.modality_dropout = modality_dropout
        self.jepa_weight = jepa_weight
        self.dense_vis_weight = dense_vis_weight
        self.deep_mid_weight = deep_mid_weight
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.encoder_lr = encoder_lr
        self.patience = patience
        self.val_fraction = val_fraction
        self.enable_ood = enable_ood
        self.ood_epochs = ood_epochs
        self.calibrate = calibrate
        self.class_weight = class_weight
        self.cat_features = cat_features
        self.use_amp_bf16 = use_amp_bf16
        self.device = device
        self.random_state = random_state
        self.verbose = verbose

    # ---------------- Input & Feature Extraction Helpers ----------------

    def _check_fitted(self) -> None:
        if not getattr(self, "is_fitted_", False) or getattr(self, "net_", None) is None:
            raise RuntimeError(f"{self.__class__.__name__} must be fitted before calling this method.")

    def _get_vision_extractor(self) -> VisionFeatureExtractor:
        ext = getattr(self, "_vision_extractor_", None)
        if ext is None:
            ext = VisionFeatureExtractor(
                backbone=self.vision_backbone,
                grid_size=self.vision_grid_size,
                batch_size=self.vision_batch_size,
                device=str(getattr(self, "device_", _resolve_device(self.device))),
                use_amp_bf16=self.use_amp_bf16,
                image_root=self.image_root,
            )
            self._vision_extractor_ = ext
        return ext

    def _split_tabular_and_images(
        self,
        X: Any,
        images: Any | None = None,
        *,
        require_images: bool = False,
    ) -> tuple[Any, Any | None]:
        """Separate tabular features `X_tab` from `images` (via explicit arg or DataFrame `image_col`)."""
        X_tab = X
        imgs = images
        if _is_dataframe(X) and self.image_col is not None and self.image_col in X.columns:
            if imgs is None:
                imgs = _extract_image_col_values(X[self.image_col].tolist())
            X_tab = X.drop(columns=[self.image_col])

        if require_images and imgs is None:
            if self.image_col is not None:
                raise ValueError(
                    f"image_col={self.image_col!r} was not found in X and no `images` argument was passed."
                )
            raise ValueError(
                "Multimodal fit() requires either `images=...` (precomputed array, paths, or PIL images) "
                "or `image_col='...'` present in a pandas DataFrame X."
            )
        return X_tab, imgs

    def _prepare_visual_tokens(
        self,
        images: Any | None,
        n_rows: int,
        img_valid: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert precomputed arrays or raw images into `(vis_tokens [N, L, D], img_valid [N])`."""
        if images is None:
            vis_dim = int(getattr(self, "vis_dim_", resolve_backbone_spec(self.vision_backbone).embed_dim))
            n_tok = 1 + int(getattr(self, "n_fine_patches_", 16))
            return np.zeros((n_rows, n_tok, vis_dim), dtype=np.float32), np.zeros(n_rows, dtype=bool)

        if is_precomputed_visual_array(images):
            vis_toks, valid = normalize_precomputed_tokens(
                images, img_valid=img_valid, grid_size=self.vision_grid_size
            )
        else:
            vis_toks, valid = self._get_vision_extractor().extract(images, img_valid=img_valid)

        if len(vis_toks) != n_rows:
            raise ValueError(
                f"Number of images ({len(vis_toks)}) does not match number of tabular rows ({n_rows})."
            )
        return vis_toks, valid

    def _resolve_hyperparams(self, n_fit: int) -> dict[str, Any]:
        small = n_fit < 1000
        jepa_w = (0.22 if small else 0.14) if self.jepa_weight == "auto" else float(self.jepa_weight)
        epochs = (45 if small else 40) if self.epochs == "auto" else int(self.epochs)
        if self.batch_size == "auto":
            bs = min(64, max(8, n_fit // 4)) if small else min(256, max(16, n_fit // 8))
        else:
            bs = min(int(self.batch_size), max(4, n_fit))
        enc_lr = (5e-4 if small else 6e-4) if self.encoder_lr == "auto" else float(self.encoder_lr)
        patience = (10 if small else 8) if self.patience == "auto" else int(self.patience)
        return {
            "small_regime": small,
            "jepa_weight": jepa_w,
            "epochs": epochs,
            "batch_size": bs,
            "encoder_lr": enc_lr,
            "patience": patience,
            "unlab_microsteps": 3 if small else 1,
        }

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
            raise ValueError(f"Unsupported class_weight={self.class_weight!r}; use 'balanced', dict, or None.")

        cw_tr = np.asarray([cw_map[c] for c in y_tr_orig], dtype=np.float32)
        cw_va = np.asarray([cw_map.get(c, 1.0) for c in y_va_orig], dtype=np.float32)
        out_tr = cw_tr * sw_tr if sw_tr is not None else cw_tr
        out_va = cw_va * sw_va if sw_va is not None else cw_va
        return out_tr, out_va

    def _compute_source_vis_stats(
        self,
        vis_pool: np.ndarray,
        iv_pool: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Compute clean source visual moment anchors `[1, 17, d_model]` for zero-label TTA."""
        valid_idx = np.where(iv_pool)[0]
        d = self.net_.encoder.d_model
        if len(valid_idx) < 2:
            return {
                "base_mu": np.zeros((1, 17, d), dtype=np.float32),
                "base_std": np.ones((1, 17, d), dtype=np.float32),
                "ad_mu": np.zeros((1, 17, d), dtype=np.float32),
                "ad_std": np.ones((1, 17, d), dtype=np.float32),
            }
        rng = np.random.default_rng(self.random_state + 77)
        if len(valid_idx) > 2048:
            sub = valid_idx[rng.choice(len(valid_idx), size=2048, replace=False)]
        else:
            sub = valid_idx
        self.net_.eval()
        bases, ads = [], []
        with torch.no_grad():
            for s in range(0, len(sub), 256):
                idx = sub[s : s + 256]
                vb = pool_fine_to_coarse(
                    torch.from_numpy(np.ascontiguousarray(vis_pool[idx], dtype=np.float32)).to(self.device_)
                )
                bases.append(self.net_.encoder.vis_adapter.raw_base(vb).cpu())
                ads.append(self.net_.encoder.vis_adapter(vb).cpu())
        b_all = torch.cat(bases, dim=0)
        a_all = torch.cat(ads, dim=0)
        return {
            "base_mu": b_all.mean(dim=0, keepdim=True).numpy().astype(np.float32),
            "base_std": b_all.std(dim=0, keepdim=True).clamp_min(1e-3).numpy().astype(np.float32),
            "ad_mu": a_all.mean(dim=0, keepdim=True).numpy().astype(np.float32),
            "ad_std": a_all.std(dim=0, keepdim=True).clamp_min(1e-3).numpy().astype(np.float32),
        }

    # ---------------- Core Fit & Predict Engine ----------------

    def _fit_core(
        self,
        X: Any,
        y: Any,
        *,
        images: Any | None = None,
        img_valid: np.ndarray | None = None,
        sample_weight: Any | None = None,
        X_unlabeled: Any | None = None,
        images_unlabeled: Any | None = None,
        img_valid_unlabeled: np.ndarray | None = None,
        eval_set: tuple[Any, ...] | None = None,
    ) -> "BaseTabJEPAMultimodal":
        t0 = time.perf_counter()
        dev = _resolve_device(self.device)
        self.device_ = dev
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(self.random_state)

        X_tab_all, imgs_all = self._split_tabular_and_images(X, images, require_images=True)
        y_arr = np.asarray(y).reshape(-1)
        n_total = len(y_arr)
        sw_arr = (
            np.asarray(sample_weight, dtype=np.float32).reshape(-1)
            if sample_weight is not None
            else None
        )
        if sw_arr is not None and len(sw_arr) != n_total:
            raise ValueError(f"sample_weight length {len(sw_arr)} != y length {n_total}")

        vis_all, iv_all = self._prepare_visual_tokens(imgs_all, n_rows=n_total, img_valid=img_valid)

        # Train / validation split
        if eval_set is not None:
            if len(eval_set) == 2:
                X_va_raw, y_va_orig = eval_set
                imgs_va = None
            elif len(eval_set) == 3:
                X_va_raw, y_va_orig, imgs_va = eval_set
            else:
                raise ValueError("eval_set must be (X_val, y_val) or (X_val, y_val, images_val).")
            X_va_tab, imgs_va = self._split_tabular_and_images(X_va_raw, imgs_va, require_images=True)
            y_va_orig = np.asarray(y_va_orig).reshape(-1)
            vis_va, iv_va = self._prepare_visual_tokens(imgs_va, n_rows=len(y_va_orig))
            X_tr_tab, y_tr_orig, vis_tr, iv_tr = X_tab_all, y_arr, vis_all, iv_all
            sw_tr, sw_va = sw_arr, None
        else:
            val_size = max(8, int(round(n_total * self.val_fraction)))
            val_size = min(val_size, max(2, n_total // 2))
            strat = None
            if self._task_hint != "regression":
                _, cnts = np.unique(y_arr, return_counts=True)
                if cnts.min() >= 2 and val_size >= len(cnts):
                    strat = y_arr
            tr_idx, va_idx = train_test_split(
                np.arange(n_total),
                test_size=val_size,
                random_state=self.random_state,
                stratify=strat,
            )
            X_tr_tab = _slice_rows(X_tab_all, tr_idx)
            X_va_tab = _slice_rows(X_tab_all, va_idx)
            y_tr_orig = y_arr[tr_idx]
            y_va_orig = y_arr[va_idx]
            vis_tr, iv_tr = vis_all[tr_idx], iv_all[tr_idx]
            vis_va, iv_va = vis_all[va_idx], iv_all[va_idx]
            sw_tr = sw_arr[tr_idx] if sw_arr is not None else None
            sw_va = sw_arr[va_idx] if sw_arr is not None else None

        sw_tr, sw_va = self._resolve_sample_weights(y_tr_orig, y_va_orig, sw_tr, sw_va)

        # Optional unlabeled multimodal pool for semi-supervised V-JEPA 2.1 + SALT co-training
        has_unlab = X_unlabeled is not None
        X_unlab_tab = None
        vis_unlab = None
        iv_unlab = None
        if has_unlab:
            X_unlab_tab, imgs_unlab = self._split_tabular_and_images(
                X_unlabeled, images_unlabeled, require_images=True
            )
            n_u = len(X_unlab_tab)
            vis_unlab, iv_unlab = self._prepare_visual_tokens(
                imgs_unlab, n_rows=n_u, img_valid=img_valid_unlabeled
            )

        # Leak-free tabular preprocessing
        task_req = "regression" if self._task_hint == "regression" else "classification"
        pre = TabularPreprocessor(
            cat_features=self.cat_features,
            max_ohe_cardinality=128,
            ple_n_bins=self.ple_n_bins,
        )
        if has_unlab and X_unlab_tab is not None:
            pre.fit(_concat_tabular(X_tr_tab, X_unlab_tab), y=None, task_type=task_req)
            pre.fit_target(y_tr_orig, task_type=task_req)
            X_tr_j, X_tr_r, m_tr = pre.transform(X_tr_tab, use_oof=False)
            X_un_j, _, m_un = pre.transform(X_unlab_tab, use_oof=False)
        else:
            pre.fit(X_tr_tab, y=y_tr_orig, task_type=task_req)
            X_tr_j, X_tr_r, m_tr = pre.transform(X_tr_tab, use_oof=True)
            X_un_j, m_un = None, None

        X_va_j, X_va_r, m_va = pre.transform(X_va_tab, use_oof=False)
        X_tr_skip = pre.transform_ple_skip(X_tr_j, X_tr_r)
        X_va_skip = pre.transform_ple_skip(X_va_j, X_va_r)

        y_tr_enc = pre.transform_target(y_tr_orig)
        y_va_enc = pre.transform_target(y_va_orig)

        self.preprocessor_ = pre
        self.n_features_in_ = pre.n_features_in_
        if _is_dataframe(X_tab_all):
            self.feature_names_in_ = np.asarray(list(X_tab_all.columns), dtype=object)
        elif hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")
        if pre.classes_ is not None:
            self.classes_ = pre.classes_

        # Visual orthonormal PCA anchor (single global RMS scalar — fit strictly on train + unlabeled pool)
        if has_unlab and vis_unlab is not None and iv_unlab is not None:
            vis_pool = np.concatenate([vis_tr, vis_unlab], axis=0)
            iv_pool = np.concatenate([iv_tr, iv_unlab], axis=0)
            X_pool_j = np.concatenate([X_tr_j, X_un_j], axis=0)  # type: ignore[list-item]
            m_pool = np.concatenate([m_tr, m_un], axis=0)  # type: ignore[list-item]
        else:
            vis_pool, iv_pool = vis_tr, iv_tr
            X_pool_j, m_pool = X_tr_j, m_tr

        self.vis_dim_ = int(vis_tr.shape[-1])
        self.n_fine_patches_ = int(max(16, vis_tr.shape[1] - 1))
        self.col_train_miss_rate_ = m_pool.mean(axis=0).astype(np.float32)
        self.vis_anchor_ = fit_visual_orthonormal_anchor(
            vis_pool, iv_pool, d_model=self.d_model, seed=self.random_state
        )

        # Resolve task output dimension & regime hyperparameters
        is_reg = pre.task_type_ == "regression"
        if is_reg:
            out_dim = 1
        else:
            assert pre.classes_ is not None
            out_dim = max(2, len(pre.classes_))
        self.out_dim_ = out_dim

        hp = self._resolve_hyperparams(len(X_tr_j))
        self.small_regime_ = bool(hp["small_regime"])
        self.resolved_hyperparams_ = dict(hp)

        # Build unified MM-JEPA v3 network (Encoder + Predictor + Spatial Cross-Attention + TabMHead)
        ple_bins = pre.ple_bins_tuple()
        encoder = MultimodalJEPAEncoder(
            num_indices=pre.num_indices_,
            cardinalities=pre.cardinalities_,
            ple_bins=ple_bins,
            n_fuse_tokens=self.n_fuse_tokens,
            n_vis_tokens=17,
            vis_dim=self.vis_dim_,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            dim_feedforward=self.d_model * 3,
            dropout=0.05,
            vis_anchor=self.vis_anchor_,
        ).to(dev)
        predictor = MultimodalJEPAPredictor(
            n_tokens=encoder.n_tokens,
            d_model=self.d_model,
            pred_dim=max(64, int(self.d_model * 3 // 4)),
            n_layers=3,
            n_heads=self.n_heads,
            dim_feedforward=self.d_model * 2,
            dropout=0.05,
        ).to(dev)
        net = MultimodalTabMNet(
            encoder=encoder,
            out_dim=out_dim,
            skip_slices=pre.ple_skip_slices_,
            predictor=predictor,
            col_train_miss_rate=self.col_train_miss_rate_,
            n_fine_patches=self.n_fine_patches_,
            k=self.tabm_k,
            hidden_dim=self.hidden_dim,
            n_hidden=3,
            dropout=0.12,
            small_regime=self.small_regime_,
        ).to(dev)

        ema_enc = copy.deepcopy(encoder).to(dev).eval()
        for p in ema_enc.parameters():
            p.requires_grad_(False)
        sigreg = VISRegularizer(num_proj=96).to(dev)

        # Differential learning rates: gentler on encoder, full LR on predictor + spatial xattn + head
        enc_params = [p for p in encoder.parameters() if p.requires_grad]
        enc_ids = {id(p) for p in enc_params}
        rest_params = [p for p in net.parameters() if p.requires_grad and id(p) not in enc_ids]
        opt = torch.optim.AdamW(
            [
                {"params": enc_params, "lr": hp["encoder_lr"], "weight_decay": 1e-2},
                {"params": rest_params, "lr": self.lr, "weight_decay": 2e-3},
            ]
        )

        # Prepare CPU tensors (move batch-by-batch to support large datasets safely on GPU or CPU)
        x_tr_t = torch.from_numpy(np.ascontiguousarray(X_tr_j, dtype=np.float32))
        s_tr_t = torch.from_numpy(np.ascontiguousarray(X_tr_skip, dtype=np.float32))
        m_tr_t = torch.from_numpy(np.ascontiguousarray(m_tr, dtype=bool))
        v_tr_t = torch.from_numpy(np.ascontiguousarray(vis_tr, dtype=np.float32))
        iv_tr_t = torch.from_numpy(np.ascontiguousarray(iv_tr, dtype=bool))
        y_tr_t = (
            torch.from_numpy(np.ascontiguousarray(y_tr_enc, dtype=np.float32))
            if is_reg
            else torch.from_numpy(np.ascontiguousarray(y_tr_enc, dtype=np.int64))
        )
        sw_tr_t = torch.from_numpy(np.ascontiguousarray(sw_tr, dtype=np.float32)) if sw_tr is not None else None

        x_va_t = torch.from_numpy(np.ascontiguousarray(X_va_j, dtype=np.float32))
        s_va_t = torch.from_numpy(np.ascontiguousarray(X_va_skip, dtype=np.float32))
        m_va_t = torch.from_numpy(np.ascontiguousarray(m_va, dtype=bool))
        v_va_t = torch.from_numpy(np.ascontiguousarray(vis_va, dtype=np.float32))
        iv_va_t = torch.from_numpy(np.ascontiguousarray(iv_va, dtype=bool))
        y_va_t = (
            torch.from_numpy(np.ascontiguousarray(y_va_enc, dtype=np.float32))
            if is_reg
            else torch.from_numpy(np.ascontiguousarray(y_va_enc, dtype=np.int64))
        )
        sw_va_t = torch.from_numpy(np.ascontiguousarray(sw_va, dtype=np.float32)) if sw_va is not None else None

        x_un_t = torch.from_numpy(np.ascontiguousarray(X_un_j, dtype=np.float32)) if X_un_j is not None else None
        m_un_t = torch.from_numpy(np.ascontiguousarray(m_un, dtype=bool)) if m_un is not None else None
        v_un_t = (
            torch.from_numpy(np.ascontiguousarray(vis_unlab, dtype=np.float32))
            if vis_unlab is not None
            else None
        )
        iv_un_t = torch.from_numpy(np.ascontiguousarray(iv_unlab, dtype=bool)) if iv_unlab is not None else None

        amp_on = bool(self.use_amp_bf16 and dev.type == "cuda")
        bs = hp["batch_size"]
        epochs = hp["epochs"]
        patience = hp["patience"]
        jepa_w = hp["jepa_weight"]
        unlab_steps = hp["unlab_microsteps"]
        N_tr = len(x_tr_t)
        steps_per_ep = max(1, math.ceil(N_tr / bs))
        total_steps = max(1, epochs * steps_per_ep)
        rng = np.random.default_rng(self.random_state)
        modes = ("joint", "tab2vis", "vis2tab")

        best_val = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        no_imp = 0
        gstep = 0

        for ep in range(epochs):
            net.train()
            perm = rng.permutation(N_tr)
            for s in range(0, N_tr, bs):
                idx = perm[s : s + bs]
                if len(idx) < 2:
                    continue
                mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * gstep / max(1, total_steps - 1)))
                opt.param_groups[0]["lr"] = hp["encoder_lr"] * mult
                opt.param_groups[1]["lr"] = self.lr * mult

                xb = x_tr_t[idx].to(dev)
                sb = s_tr_t[idx].to(dev)
                mb = m_tr_t[idx].to(dev)
                vb = v_tr_t[idx].to(dev)
                iv = iv_tr_t[idx].to(dev)
                yb = y_tr_t[idx].to(dev)
                wb = sw_tr_t[idx].to(dev) if sw_tr_t is not None else None
                B = xb.size(0)

                # Asymmetric Modality Dropout (`15%` default) — trains head to use calibrated SALT imputation!
                if self.modality_dropout > 0.0:
                    drop_v = torch.rand(B, device=dev) < self.modality_dropout
                    iv_eff = iv & (~drop_v)
                    vb_eff = torch.where(iv_eff.view(B, 1, 1), vb, torch.zeros_like(vb))
                    drop_t = (torch.rand((B, mb.size(1)), device=dev) < 0.08) & (~mb)
                    mb_eff = mb | drop_t
                else:
                    iv_eff, vb_eff, mb_eff = iv, vb, mb

                use_vis_imp_train = (self.modality_dropout > 0.0) and (ep >= 2)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_on):
                    out = net(
                        xb,
                        vb_eff,
                        x_skip=sb,
                        tab_miss_raw=mb_eff,
                        img_valid=iv_eff,
                        impute_tab=False,
                        impute_vis=use_vis_imp_train,
                    )
                    if is_reg:
                        per_k = F.mse_loss(out.squeeze(-1), yb.unsqueeze(1).expand_as(out.squeeze(-1)), reduction="none")
                        row_l = per_k.mean(dim=1)
                    else:
                        K = out.size(1)
                        ce = F.cross_entropy(
                            out.reshape(B * K, out_dim),
                            yb.unsqueeze(1).expand(B, K).reshape(B * K),
                            reduction="none",
                        ).reshape(B, K)
                        row_l = ce.mean(dim=1)
                    if wb is not None:
                        sup_l = (row_l * wb).sum() / wb.sum().clamp_min(1e-6)
                    else:
                        sup_l = row_l.mean()

                    if jepa_w > 0.0:
                        j_l, _ = compute_vjepa21_salt_loss(
                            encoder,
                            ema_enc,
                            predictor,
                            sigreg,
                            xb,
                            vb,
                            mb,
                            iv,
                            mode=modes[gstep % 3],
                            sigreg_weight=0.05,
                            dense_vis_weight=self.dense_vis_weight,
                            deep_mid_weight=self.deep_mid_weight,
                        )
                        loss = sup_l + jepa_w * j_l
                    else:
                        loss = sup_l

                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

                # Semi-supervised unlabeled V-JEPA 2.1 + SALT micro-steps
                if x_un_t is not None and m_un_t is not None and v_un_t is not None and iv_un_t is not None and jepa_w > 0.0:
                    N_u = len(x_un_t)
                    u_bs = min(256, N_u)
                    if u_bs >= 4:
                        for ui in range(unlab_steps):
                            uidx = rng.choice(N_u, size=u_bs, replace=False)
                            opt.zero_grad(set_to_none=True)
                            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_on):
                                u_l, _ = compute_vjepa21_salt_loss(
                                    encoder,
                                    ema_enc,
                                    predictor,
                                    sigreg,
                                    x_un_t[uidx].to(dev),
                                    v_un_t[uidx].to(dev),
                                    m_un_t[uidx].to(dev),
                                    iv_un_t[uidx].to(dev),
                                    mode=modes[(gstep + ui) % 3],
                                    sigreg_weight=0.06,
                                    dense_vis_weight=self.dense_vis_weight,
                                    deep_mid_weight=self.deep_mid_weight,
                                )
                                (0.75 * jepa_w * u_l).backward()
                            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                            opt.step()

                # Update target EMA encoder
                with torch.no_grad():
                    for pt, pc in zip(ema_enc.parameters(), encoder.parameters()):
                        if pc.requires_grad:
                            pt.data.mul_(0.996).add_(pc.data, alpha=0.004)
                gstep += 1

            # Validation evaluation (clean + calibrated visual imputation if any val images are missing)
            val_loss = self._eval_val_loss(net, x_va_t, s_va_t, m_va_t, v_va_t, iv_va_t, y_va_t, sw_va_t, is_reg)
            if self.verbose and ((ep + 1) % 5 == 0 or ep == 0):
                print(f"[TabJEPAMultimodal] ep={ep + 1:02d}/{epochs} val_loss={val_loss:.5f}")
            if val_loss < best_val - 1e-5:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        if best_state is not None:
            net.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        net.eval()

        self.net_ = net
        self.val_loss_ = float(best_val)
        self._pre_adapt_vis_state_: dict[str, torch.Tensor] | None = None
        self.tta_stats_: dict[str, float] | None = None

        # Persist source visual moment statistics for zero-label TTA
        self.src_vis_stats_ = self._compute_source_vis_stats(vis_pool, iv_pool)

        # Post-hoc calibration (Temperature Scaling + Split Conformal scores on clean validation split)
        val_mean, val_std = self._predict_tensors(x_va_t, s_va_t, m_va_t, v_va_t, iv_va_t)
        if is_reg:
            self.temperature_ = 1.0
            y_va_pred = pre.inverse_transform_target(val_mean)
            y_va_sd = (val_std.astype(np.float64) * pre.y_std_).astype(np.float32)
            self.conformal_adaptive_ = bool(np.mean(y_va_sd) > 1e-5)
            self.conformal_scores_ = compute_conformal_reg_scores(
                y_va_orig.astype(np.float32),
                y_va_pred,
                std_val=y_va_sd if self.conformal_adaptive_ else None,
            )
        else:
            if self.calibrate:
                self.temperature_ = fit_temperature_scaling(val_mean, y_va_enc)
            else:
                self.temperature_ = 1.0
            probs_va = apply_temperature(val_mean, self.temperature_)
            self.conformal_adaptive_ = False
            self.conformal_scores_ = compute_conformal_cls_scores(probs_va, y_va_enc)

        # Optional untouched pure-unsupervised V-JEPA 2.1 + SALT snapshot for Zero-Label Cross-Modal OOD
        self.ood_encoder_: MultimodalJEPAEncoder | None = None
        self.ood_target_encoder_: MultimodalJEPAEncoder | None = None
        self.ood_predictor_: MultimodalJEPAPredictor | None = None
        self.ood_cal_stats_: dict[str, float] | None = None
        if self.enable_ood:
            self._fit_ood_from_prepared(X_pool_j, m_pool, vis_pool, iv_pool, epochs=self.ood_epochs)

        self.train_time_sec_ = float(time.perf_counter() - t0)
        self.is_fitted_ = True
        return self

    @torch.no_grad()
    def _eval_val_loss(
        self,
        net: MultimodalTabMNet,
        x_va: torch.Tensor,
        s_va: torch.Tensor,
        m_va: torch.Tensor,
        v_va: torch.Tensor,
        iv_va: torch.Tensor,
        y_va: torch.Tensor,
        sw_va: torch.Tensor | None,
        is_reg: bool,
    ) -> float:
        net.eval()
        dev = self.device_
        N = len(x_va)
        losses, weights = [], []
        for s in range(0, N, 256):
            e = min(N, s + 256)
            out = net(
                x_va[s:e].to(dev),
                v_va[s:e].to(dev),
                x_skip=s_va[s:e].to(dev),
                tab_miss_raw=m_va[s:e].to(dev),
                img_valid=iv_va[s:e].to(dev),
                impute_tab=True,
                impute_vis=(self.modality_dropout > 0.0),
            )
            yb = y_va[s:e].to(dev)
            if is_reg:
                pred = out.squeeze(-1).mean(dim=1)
                row_l = (pred - yb).square()
            else:
                probs = F.softmax(out, dim=-1).mean(dim=1).clamp(1e-7, 1.0 - 1e-7)
                row_l = F.nll_loss(probs.log(), yb, reduction="none")
            if sw_va is not None:
                wb = sw_va[s:e].to(dev)
                losses.append((row_l * wb).sum().item())
                weights.append(wb.sum().item())
            else:
                losses.append(row_l.sum().item())
                weights.append(float(e - s))
        return float(sum(losses) / max(1e-6, sum(weights)))

    @torch.no_grad()
    def _predict_tensors(
        self,
        x_t: torch.Tensor,
        s_t: torch.Tensor,
        m_t: torch.Tensor,
        v_t: torch.Tensor,
        iv_t: torch.Tensor,
        *,
        impute_tab: bool = True,
        impute_vis: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(mean_pred, epistemic_std)` across the `k` TabM BatchEnsemble sub-models."""
        self.net_.eval()
        dev = self.device_
        is_reg = self.preprocessor_.task_type_ == "regression"
        use_vis_imp = (self.modality_dropout > 0.0) if impute_vis is None else bool(impute_vis)

        means, stds = [], []
        N = len(x_t)
        for s in range(0, N, 256):
            e = min(N, s + 256)
            out = self.net_(
                x_t[s:e].to(dev),
                v_t[s:e].to(dev),
                x_skip=s_t[s:e].to(dev),
                tab_miss_raw=m_t[s:e].to(dev),
                img_valid=iv_t[s:e].to(dev),
                impute_tab=impute_tab,
                impute_vis=use_vis_imp,
            )
            if is_reg:
                p_k = out.squeeze(-1).float()  # [B, k]
                means.append(p_k.mean(dim=1).cpu().numpy())
                stds.append(p_k.std(dim=1, unbiased=False).cpu().numpy())
            else:
                p_k = F.softmax(out.float(), dim=-1)  # [B, k, C]
                means.append(p_k.mean(dim=1).cpu().numpy())
                stds.append(p_k.std(dim=1, unbiased=False).mean(dim=-1).cpu().numpy())

        return np.concatenate(means, axis=0).astype(np.float32), np.concatenate(stds, axis=0).astype(np.float32)

    def _transform_inputs(
        self,
        X: Any,
        images: Any | None = None,
        img_valid: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X_tab, imgs = self._split_tabular_and_images(X, images, require_images=False)
        X_j, X_r, miss = self.preprocessor_.transform(X_tab, use_oof=False)
        X_skip = self.preprocessor_.transform_ple_skip(X_j, X_r)
        vis_toks, iv = self._prepare_visual_tokens(imgs, n_rows=len(X_j), img_valid=img_valid)
        return X_j, X_skip, miss, vis_toks, iv

    def _predict_full(
        self,
        X: Any,
        images: Any | None = None,
        img_valid: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._check_fitted()
        X_j, X_skip, miss, vis_toks, iv = self._transform_inputs(X, images=images, img_valid=img_valid)
        return self._predict_tensors(
            torch.from_numpy(np.ascontiguousarray(X_j, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(X_skip, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(miss, dtype=bool)),
            torch.from_numpy(np.ascontiguousarray(vis_toks, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(iv, dtype=bool)),
        )

    # ---------------- Multimodal JEPA Superpowers ----------------

    def _fit_ood_from_prepared(
        self,
        X_j: np.ndarray,
        miss: np.ndarray,
        vis_toks: np.ndarray,
        iv: np.ndarray,
        *,
        epochs: int = 25,
    ) -> None:
        pre = self.preprocessor_
        ood_enc = MultimodalJEPAEncoder(
            num_indices=pre.num_indices_,
            cardinalities=pre.cardinalities_,
            ple_bins=pre.ple_bins_tuple(),
            n_fuse_tokens=self.n_fuse_tokens,
            n_vis_tokens=17,
            vis_dim=self.vis_dim_,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            dim_feedforward=self.d_model * 3,
            dropout=0.05,
            vis_anchor=self.vis_anchor_,
        ).to(self.device_)
        ood_pred = MultimodalJEPAPredictor(
            n_tokens=ood_enc.n_tokens,
            d_model=self.d_model,
            pred_dim=max(64, int(self.d_model * 3 // 4)),
            n_layers=3,
            n_heads=self.n_heads,
            dim_feedforward=self.d_model * 2,
            dropout=0.05,
        ).to(self.device_)
        ood_tgt, cal_stats = pretrain_multimodal_ood_backbone(
            ood_enc,
            ood_pred,
            X_j,
            miss,
            vis_toks,
            iv,
            epochs=int(epochs),
            batch_size=256,
            lr=1e-3,
            seed=self.random_state + 101,
            device=self.device_,
            use_amp_bf16=self.use_amp_bf16,
        )
        self.ood_encoder_ = ood_enc
        self.ood_target_encoder_ = ood_tgt
        self.ood_predictor_ = ood_pred
        self.ood_cal_stats_ = cal_stats

    def fit_ood(
        self,
        X: Any,
        images: Any | None = None,
        *,
        img_valid: np.ndarray | None = None,
        epochs: int | None = None,
    ) -> "BaseTabJEPAMultimodal":
        """Train an untouched pure-unsupervised `V-JEPA 2.1 + SALT` snapshot for Zero-Label Cross-Modal OOD.

        Uses zero labels! Necessary because supervised co-training compresses label-irrelevant visual
        correlations; keeping an untouched unsupervised JEPA snapshot achieves 0.86-0.94 AUROC on
        cross-modal record mismatch detection (e.g. wrong patient X-ray / wrong car photo).
        """
        self._check_fitted()
        X_j, _, miss, vis_toks, iv = self._transform_inputs(X, images=images, img_valid=img_valid)
        self._fit_ood_from_prepared(X_j, miss, vis_toks, iv, epochs=int(epochs or self.ood_epochs))
        return self

    def ood_score(
        self,
        X: Any,
        images: Any | None = None,
        *,
        img_valid: np.ndarray | None = None,
        return_components: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Zero-label symmetric Cross-Modal OOD score (higher = stronger table-image mismatch).

        Requires `enable_ood=True` during `fit()` or an explicit `fit_ood(X_ref, images=...)` call.
        """
        self._check_fitted()
        if (
            self.ood_encoder_ is None
            or self.ood_target_encoder_ is None
            or self.ood_predictor_ is None
            or self.ood_cal_stats_ is None
        ):
            raise RuntimeError(
                "Cross-modal OOD snapshot is not fitted. Initialize with `enable_ood=True` "
                "or call `model.fit_ood(X_train, images=images_train)` first."
            )
        X_j, _, miss, vis_toks, iv = self._transform_inputs(X, images=images, img_valid=img_valid)
        e_t2v, e_v2t = compute_cross_modal_ood_errors(
            self.ood_encoder_,
            self.ood_target_encoder_,
            self.ood_predictor_,
            X_j,
            miss,
            vis_toks,
            iv,
            device=self.device_,
        )
        cal = self.ood_cal_stats_
        z_t2v = (e_t2v - cal["t2v_mean"]) / cal["t2v_std"]
        z_v2t = (e_v2t - cal["v2t_mean"]) / cal["v2t_std"]
        sym = (0.5 * (z_t2v + z_v2t)).astype(np.float32)
        if return_components:
            return sym, e_t2v.astype(np.float32), e_v2t.astype(np.float32)
        return sym

    @torch.no_grad()
    def encode(
        self,
        X: Any,
        images: Any | None = None,
        *,
        img_valid: np.ndarray | None = None,
    ) -> np.ndarray:
        """Extract fused multimodal embeddings `[N, D_fused]` (`Tab + Vis + Fusion + Skip`)."""
        self._check_fitted()
        X_j, X_skip, miss, vis_toks, iv = self._transform_inputs(X, images=images, img_valid=img_valid)
        self.net_.eval()
        dev = self.device_
        use_vis_imp = self.modality_dropout > 0.0
        feats = []
        N = len(X_j)
        for s in range(0, N, 256):
            e = min(N, s + 256)
            f = self.net_.extract_fused_features(
                torch.from_numpy(np.ascontiguousarray(X_j[s:e], dtype=np.float32)).to(dev),
                torch.from_numpy(np.ascontiguousarray(vis_toks[s:e], dtype=np.float32)).to(dev),
                x_skip=torch.from_numpy(np.ascontiguousarray(X_skip[s:e], dtype=np.float32)).to(dev),
                tab_miss_raw=torch.from_numpy(np.ascontiguousarray(miss[s:e], dtype=bool)).to(dev),
                img_valid=torch.from_numpy(np.ascontiguousarray(iv[s:e], dtype=bool)).to(dev),
                impute_tab=True,
                impute_vis=use_vis_imp,
            )
            feats.append(f.cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)

    def representation_health(
        self,
        X: Any,
        images: Any | None = None,
        *,
        img_valid: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Amplitude-gated RankMe & dead-dim diagnostics separately for `tabular`, `fusion`, and `visual`."""
        self._check_fitted()
        X_j, _, miss, vis_toks, iv = self._transform_inputs(X, images=images, img_valid=img_valid)
        return compute_multimodal_health(
            self.net_.encoder, X_j, miss, vis_toks, iv, device=self.device_
        )

    def predict_uncertainty(
        self,
        X: Any,
        images: Any | None = None,
        *,
        img_valid: np.ndarray | None = None,
    ) -> np.ndarray:
        """Per-row TabM epistemic uncertainty `[N]` (in target units for regression; mean class std for cls)."""
        _, sd = self._predict_full(X, images=images, img_valid=img_valid)
        if self.preprocessor_.task_type_ == "regression":
            return (sd.astype(np.float64) * self.preprocessor_.y_std_).astype(np.float32)
        return sd.astype(np.float32)

    def adapt(
        self,
        X_unlabeled: Any,
        images: Any | None = None,
        *,
        img_valid: np.ndarray | None = None,
        mode: str = "selective",
        steps: int = 25,
        lr: float = 1e-3,
        batch_size: int = 256,
        inplace: bool = False,
    ) -> "BaseTabJEPAMultimodal":
        """CARAT / SuMi Reliability-Gated Selective Zero-Label Visual Test-Time Adaptation (TTA).

        Adapts ONLY the ~8k-parameter visual calibration layer (`tta_*`, `out_norm`) to recover from
        camera/scanner pixel shifts (exposure, blur, contrast, noise) using zero shifted labels.
        Defaults to `inplace=False` (returns an adapted copy); call `reset_adaptation()` if `inplace=True`.
        """
        self._check_fitted()
        if mode not in ("selective", "align_only", "fixed"):
            raise ValueError(f"Unknown TTA mode {mode!r}; choose 'selective', 'align_only', or 'fixed'.")

        spec = resolve_backbone_spec(self.vision_backbone)
        if not spec.tta_recommended:
            warnings.warn(
                f"Visual test-time adaptation (`adapt()`) is not recommended for vision-language "
                f"backbone '{self.vision_backbone}' (empirical blur-shift benchmarks showed degradation). "
                f"Use self-supervised ViT backbones ('dinov2', 'dinov3', 'rad-dino') for pixel-shift TTA.",
                UserWarning,
                stacklevel=2,
            )

        target = self if inplace else copy.deepcopy(self)
        if getattr(target, "_pre_adapt_vis_state_", None) is None:
            target._pre_adapt_vis_state_ = {
                k: v.detach().cpu().clone()
                for k, v in target.net_.encoder.vis_adapter.state_dict().items()
            }

        X_j, _, miss, vis_toks, iv = target._transform_inputs(
            X_unlabeled, images=images, img_valid=img_valid
        )
        adapted_net, tta_stats = adapt_multimodal_tta(
            target.net_,
            X_j,
            miss,
            vis_toks,
            iv,
            target.src_vis_stats_,
            mode=mode,
            steps=steps,
            lr=lr,
            batch_size=batch_size,
            seed=target.random_state,
            device=target.device_,
        )
        target.net_ = adapted_net
        target.tta_stats_ = tta_stats
        return target

    def reset_adaptation(self) -> "BaseTabJEPAMultimodal":
        """Revert visual calibrator weights modified by `.adapt(..., inplace=True)`."""
        state = getattr(self, "_pre_adapt_vis_state_", None)
        if state is not None and getattr(self, "net_", None) is not None:
            self.net_.encoder.vis_adapter.load_state_dict({k: v.to(self.device_) for k, v in state.items()})
            self._pre_adapt_vis_state_ = None
            self.tta_stats_ = None
        return self

    def explain_config(self) -> str:
        """Human-readable summary of the fitted multimodal architecture, regime, and diagnostics."""
        self._check_fitted()
        pre = self.preprocessor_
        hp = getattr(self, "resolved_hyperparams_", {})
        spec = resolve_backbone_spec(self.vision_backbone)
        lines = [
            f"TabJEPA Multimodal Configuration ({self.__class__.__name__})",
            f"  Tabular   : D={pre.n_features_in_} ({len(pre.num_indices_)} num, {len(pre.cat_indices_)} cat), "
            f"task={pre.task_type_}, PLE_bins={pre.ple_n_bins_}",
            f"  Vision    : backbone='{self.vision_backbone}' ({spec.model_id}), vis_dim={self.vis_dim_}, "
            f"fine_patches={self.n_fine_patches_} -> coarse=17 (4x4+CLS)",
            f"  JEPA v3   : d={self.d_model}, L={self.n_layers}, H={self.n_heads}, F={self.n_fuse_tokens} fusion | "
            f"ModDrop={self.modality_dropout:.2f}, jepa_w={hp.get('jepa_weight', self.jepa_weight)}, "
            f"dense_w={self.dense_vis_weight}, deep_mid_w={self.deep_mid_weight}",
            f"  Readout   : TabM(k={self.tabm_k}, h={self.hidden_dim}), val_loss={self.val_loss_:.4f}, "
            f"T={self.temperature_:.3f}, OOD_snapshot={'fitted' if self.ood_encoder_ is not None else 'not fitted'}",
        ]
        return "\n".join(lines)

    # ---------------- Serialization (format_version=5) ----------------

    def save_model(self, path: str | Path) -> Path:
        """Save full multimodal TabJEPA model (excluding frozen HF/timm backbone weights) to disk."""
        self._check_fitted()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        ood_blob = None
        if (
            self.ood_encoder_ is not None
            and self.ood_target_encoder_ is not None
            and self.ood_predictor_ is not None
            and self.ood_cal_stats_ is not None
        ):
            ood_blob = {
                "ood_encoder": {k: v.cpu() for k, v in self.ood_encoder_.state_dict().items()},
                "ood_target_encoder": {k: v.cpu() for k, v in self.ood_target_encoder_.state_dict().items()},
                "ood_predictor": {k: v.cpu() for k, v in self.ood_predictor_.state_dict().items()},
                "ood_cal_stats": dict(self.ood_cal_stats_),
            }

        init_params = self.get_params()
        if isinstance(init_params.get("image_root"), Path):
            init_params["image_root"] = str(init_params["image_root"])

        blob = {
            "format_version": 5,
            "estimator_class": self.__class__.__name__,
            "init_params": init_params,
            "preprocessor": self.preprocessor_.state_dict(),
            "feature_names_in": (
                self.feature_names_in_.tolist() if hasattr(self, "feature_names_in_") else None
            ),
            "vis_dim": int(self.vis_dim_),
            "n_fine_patches": int(self.n_fine_patches_),
            "out_dim": int(self.out_dim_),
            "small_regime": bool(self.small_regime_),
            "resolved_hyperparams": dict(getattr(self, "resolved_hyperparams_", {})),
            "col_train_miss_rate": self.col_train_miss_rate_,
            "vis_anchor": self.vis_anchor_,
            "net_state": {k: v.cpu() for k, v in self.net_.state_dict().items()},
            "src_vis_stats": self.src_vis_stats_,
            "val_loss": float(self.val_loss_),
            "temperature": float(self.temperature_),
            "conformal_scores": self.conformal_scores_,
            "conformal_adaptive": bool(self.conformal_adaptive_),
            "ood_snapshot": ood_blob,
            "train_time_sec": float(getattr(self, "train_time_sec_", 0.0)),
        }
        torch.save(blob, out_path)
        return out_path

    @classmethod
    def load_model(cls, path: str | Path, device: str = "auto") -> "BaseTabJEPAMultimodal":
        """Load a saved multimodal `.tjepa` checkpoint (`format_version=5`)."""
        dev = _resolve_device(device)
        blob = torch.load(path, map_location=dev, weights_only=False)
        if int(blob.get("format_version", 0)) != 5:
            raise ValueError(
                f"Expected multimodal format_version=5, got {blob.get('format_version')!r}."
            )

        target_cls = cls
        if cls is BaseTabJEPAMultimodal:
            cname = blob.get("estimator_class")
            if cname == "TabJEPAMultimodalClassifier":
                target_cls = TabJEPAMultimodalClassifier
            elif cname == "TabJEPAMultimodalRegressor":
                target_cls = TabJEPAMultimodalRegressor

        params = dict(blob["init_params"])
        params["device"] = str(dev)
        est = target_cls(**params)
        est.device_ = dev
        est.preprocessor_ = TabularPreprocessor.from_state_dict(blob["preprocessor"])
        est.n_features_in_ = est.preprocessor_.n_features_in_
        if blob.get("feature_names_in") is not None:
            est.feature_names_in_ = np.asarray(blob["feature_names_in"], dtype=object)
        if est.preprocessor_.classes_ is not None:
            est.classes_ = est.preprocessor_.classes_

        est.vis_dim_ = int(blob["vis_dim"])
        est.n_fine_patches_ = int(blob["n_fine_patches"])
        est.out_dim_ = int(blob["out_dim"])
        est.small_regime_ = bool(blob["small_regime"])
        est.resolved_hyperparams_ = dict(blob.get("resolved_hyperparams", {}))
        est.col_train_miss_rate_ = np.asarray(blob["col_train_miss_rate"], dtype=np.float32)
        est.vis_anchor_ = tuple(np.asarray(a, dtype=np.float32) for a in blob["vis_anchor"])

        pre = est.preprocessor_

        def _make_enc() -> MultimodalJEPAEncoder:
            return MultimodalJEPAEncoder(
                num_indices=pre.num_indices_,
                cardinalities=pre.cardinalities_,
                ple_bins=pre.ple_bins_tuple(),
                n_fuse_tokens=est.n_fuse_tokens,
                n_vis_tokens=17,
                vis_dim=est.vis_dim_,
                d_model=est.d_model,
                n_layers=est.n_layers,
                n_heads=est.n_heads,
                dim_feedforward=est.d_model * 3,
                dropout=0.05,
                vis_anchor=est.vis_anchor_,
            ).to(dev)

        def _make_pred(n_tok: int) -> MultimodalJEPAPredictor:
            return MultimodalJEPAPredictor(
                n_tokens=n_tok,
                d_model=est.d_model,
                pred_dim=max(64, int(est.d_model * 3 // 4)),
                n_layers=3,
                n_heads=est.n_heads,
                dim_feedforward=est.d_model * 2,
                dropout=0.05,
            ).to(dev)

        enc = _make_enc()
        pred = _make_pred(enc.n_tokens)
        net = MultimodalTabMNet(
            encoder=enc,
            out_dim=est.out_dim_,
            skip_slices=pre.ple_skip_slices_,
            predictor=pred,
            col_train_miss_rate=est.col_train_miss_rate_,
            n_fine_patches=est.n_fine_patches_,
            k=est.tabm_k,
            hidden_dim=est.hidden_dim,
            n_hidden=3,
            dropout=0.12,
            small_regime=est.small_regime_,
        ).to(dev)
        net.load_state_dict({k: v.to(dev) for k, v in blob["net_state"].items()})
        net.eval()
        est.net_ = net

        est.src_vis_stats_ = {
            k: np.asarray(v, dtype=np.float32) for k, v in blob["src_vis_stats"].items()
        }
        est.val_loss_ = float(blob["val_loss"])
        est.temperature_ = float(blob.get("temperature", 1.0))
        est.conformal_scores_ = blob.get("conformal_scores")
        est.conformal_adaptive_ = bool(blob.get("conformal_adaptive", False))
        est.train_time_sec_ = float(blob.get("train_time_sec", 0.0))
        est._pre_adapt_vis_state_ = None
        est.tta_stats_ = None

        ood_blob = blob.get("ood_snapshot")
        if ood_blob is not None:
            o_enc = _make_enc()
            o_enc.load_state_dict({k: v.to(dev) for k, v in ood_blob["ood_encoder"].items()})
            o_enc.eval()
            o_tgt = _make_enc()
            o_tgt.load_state_dict({k: v.to(dev) for k, v in ood_blob["ood_target_encoder"].items()})
            o_tgt.eval()
            o_prd = _make_pred(o_enc.n_tokens)
            o_prd.load_state_dict({k: v.to(dev) for k, v in ood_blob["ood_predictor"].items()})
            o_prd.eval()
            est.ood_encoder_ = o_enc
            est.ood_target_encoder_ = o_tgt
            est.ood_predictor_ = o_prd
            est.ood_cal_stats_ = dict(ood_blob["ood_cal_stats"])
        else:
            est.ood_encoder_ = None
            est.ood_target_encoder_ = None
            est.ood_predictor_ = None
            est.ood_cal_stats_ = None

        est.is_fitted_ = True
        return est


class TabJEPAMultimodalClassifier(ClassifierMixin, BaseTabJEPAMultimodal):
    """Multimodal Tabular + Vision Classifier powered by Cross-Modal JEPA."""

    _task_hint = "classification"

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        images: Any | None = None,
        img_valid: np.ndarray | None = None,
        sample_weight: Any | None = None,
        X_unlabeled: Any | None = None,
        images_unlabeled: Any | None = None,
        img_valid_unlabeled: np.ndarray | None = None,
        eval_set: tuple[Any, ...] | None = None,
    ) -> "TabJEPAMultimodalClassifier":
        self._fit_core(
            X,
            y,
            images=images,
            img_valid=img_valid,
            sample_weight=sample_weight,
            X_unlabeled=X_unlabeled,
            images_unlabeled=images_unlabeled,
            img_valid_unlabeled=img_valid_unlabeled,
            eval_set=eval_set,
        )
        return self

    def predict_proba(
        self,
        X: Any,
        images: Any | None = None,
        *,
        img_valid: np.ndarray | None = None,
    ) -> np.ndarray:
        probs, _ = self._predict_full(X, images=images, img_valid=img_valid)
        return apply_temperature(probs, getattr(self, "temperature_", 1.0))

    def predict(
        self,
        X: Any,
        images: Any | None = None,
        *,
        img_valid: np.ndarray | None = None,
    ) -> np.ndarray:
        probs = self.predict_proba(X, images=images, img_valid=img_valid)
        idx = np.argmax(probs, axis=1)
        return self.preprocessor_.inverse_transform_target(idx)

    def predict_set(
        self,
        X: Any,
        images: Any | None = None,
        *,
        img_valid: np.ndarray | None = None,
        alpha: float = 0.10,
    ) -> list[np.ndarray]:
        """Split Conformal (LAC) prediction sets with finite-sample `1 - alpha` coverage guarantee."""
        self._check_fitted()
        if self.conformal_scores_ is None:
            raise RuntimeError("Conformal calibration scores are unavailable on this checkpoint.")
        probs = self.predict_proba(X, images=images, img_valid=img_valid)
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


class TabJEPAMultimodalRegressor(RegressorMixin, BaseTabJEPAMultimodal):
    """Multimodal Tabular + Vision Regressor powered by Cross-Modal JEPA."""

    _task_hint = "regression"

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        images: Any | None = None,
        img_valid: np.ndarray | None = None,
        sample_weight: Any | None = None,
        X_unlabeled: Any | None = None,
        images_unlabeled: Any | None = None,
        img_valid_unlabeled: np.ndarray | None = None,
        eval_set: tuple[Any, ...] | None = None,
    ) -> "TabJEPAMultimodalRegressor":
        self._fit_core(
            X,
            y,
            images=images,
            img_valid=img_valid,
            sample_weight=sample_weight,
            X_unlabeled=X_unlabeled,
            images_unlabeled=images_unlabeled,
            img_valid_unlabeled=img_valid_unlabeled,
            eval_set=eval_set,
        )
        return self

    def predict(
        self,
        X: Any,
        images: Any | None = None,
        *,
        img_valid: np.ndarray | None = None,
        return_std: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        mean_sc, sd_sc = self._predict_full(X, images=images, img_valid=img_valid)
        y_pred = self.preprocessor_.inverse_transform_target(mean_sc)
        if not return_std:
            return y_pred
        y_std = (sd_sc.astype(np.float64) * self.preprocessor_.y_std_).astype(np.float32)
        return y_pred, y_std

    def predict_interval(
        self,
        X: Any,
        images: Any | None = None,
        *,
        img_valid: np.ndarray | None = None,
        alpha: float = 0.10,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Adaptive Split Conformal prediction intervals `(y_pred, lower, upper)` at `1 - alpha` coverage."""
        self._check_fitted()
        if self.conformal_scores_ is None:
            raise RuntimeError("Conformal calibration scores are unavailable on this checkpoint.")
        y_pred, y_std = self.predict(X, images=images, img_valid=img_valid, return_std=True)
        q = conformal_quantile(self.conformal_scores_, alpha=alpha)
        if self.conformal_adaptive_:
            half = (q * np.maximum(y_std.astype(np.float64), 1e-4)).astype(np.float32)
        else:
            half = np.full_like(y_pred, q, dtype=np.float32)
        return y_pred, (y_pred - half).astype(np.float32), (y_pred + half).astype(np.float32)
