"""Scikit-learn / XGBoost-style 3D Set and Sequence Tabular JEPA estimators.

Provides `TabJEPASetRegressor` and `TabJEPASetClassifier` for hierarchical / 1-to-many
tabular datasets where each parent sample combines optional fixed global features
(`X_global`) with a variable-length collection of child records (`X_child[i]` of shape
`(L_i, D_c)`), supporting both permutation-invariant unordered sets (`ordered=False`)
and chronological sequences (`ordered=True`) with zero extra dependencies beyond core
`tabjepa`.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import train_test_split

from tabjepa.set_jepa import (
    SetBatchArrays,
    SetTabJEPANet,
    SetTabularPreprocessor,
    compute_compact_summaries,
    normalize_set_inputs,
    pretrain_set_ood_backbone,
)
from tabjepa.superpowers import (
    apply_temperature,
    compute_conformal_cls_scores,
    compute_conformal_reg_scores,
    conformal_quantile,
    fit_temperature_scaling,
)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _to_tensors(d: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "X_global": torch.tensor(d["X_global"], dtype=torch.float32, device=device),
        "g_missing": torch.tensor(d["g_missing"], dtype=torch.bool, device=device),
        "X_child": torch.tensor(d["X_child"], dtype=torch.float32, device=device),
        "c_missing": torch.tensor(d["c_missing"], dtype=torch.bool, device=device),
        "child_mask": torch.tensor(d["child_mask"], dtype=torch.bool, device=device),
        "child_pos": torch.tensor(d["child_pos"], dtype=torch.float32, device=device),
        "child_weights": torch.tensor(d["child_weights"], dtype=torch.float32, device=device),
        "X_summary": torch.tensor(d["X_summary"], dtype=torch.float32, device=device),
    }


def _slice_set_batch(batch: SetBatchArrays, idx: np.ndarray) -> SetBatchArrays:
    return SetBatchArrays(
        X_global=batch.X_global[idx],
        X_child=batch.X_child[idx],
        child_mask=batch.child_mask[idx],
        child_pos=batch.child_pos[idx],
        child_weights=batch.child_weights[idx] if batch.child_weights is not None else None,
        global_feature_names=batch.global_feature_names,
        child_feature_names=batch.child_feature_names,
    )


def _concat_set_batches(a: SetBatchArrays, b: SetBatchArrays) -> SetBatchArrays:
    l_max = max(a.X_child.shape[1], b.X_child.shape[1])

    def _pad_l(arr: np.ndarray, pad_val: Any = 0) -> np.ndarray:
        if arr.shape[1] == l_max:
            return arr
        pad_shape = list(arr.shape)
        pad_shape[1] = l_max - arr.shape[1]
        pad = np.full(pad_shape, pad_val, dtype=arr.dtype)
        return np.concatenate([arr, pad], axis=1)

    w_out = None
    if a.child_weights is not None and b.child_weights is not None:
        w_out = np.concatenate([_pad_l(a.child_weights, 0.0), _pad_l(b.child_weights, 0.0)], axis=0)
    return SetBatchArrays(
        X_global=np.concatenate([a.X_global, b.X_global], axis=0),
        X_child=np.concatenate([_pad_l(a.X_child, 0), _pad_l(b.X_child, 0)], axis=0),
        child_mask=np.concatenate([_pad_l(a.child_mask, False), _pad_l(b.child_mask, False)], axis=0),
        child_pos=np.concatenate([_pad_l(a.child_pos, 0.0), _pad_l(b.child_pos, 0.0)], axis=0),
        child_weights=w_out,
        global_feature_names=a.global_feature_names,
        child_feature_names=a.child_feature_names,
    )


class BaseTabJEPASet(BaseEstimator):
    """Base scikit-learn compatible estimator for 3D Set & Sequence Tabular JEPA."""

    _task_hint: str = "regression"

    def __init__(
        self,
        *,
        ordered: bool = False,
        d_model: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        n_fusion: int = 4,
        tabm_k: int = 16,
        hidden_dim: int = 224,
        ple_n_bins: int = 16,
        dropout: float = 0.10,
        use_summary_skip: bool = False,
        missing_robust: bool = False,
        sensor_drop_prob: float = 0.20,
        jepa_weight: float | str = "auto",
        aux_recon_weight: float = 0.50,
        sigreg_weight: float = 0.06,
        loss_fn: str = "auto",
        epochs: int | str = "auto",
        batch_size: int | str = "auto",
        lr: float = 1.5e-3,
        weight_decay: float = 2.5e-4,
        patience: int | str = "auto",
        val_fraction: float = 0.15,
        enable_ood: bool = False,
        ood_epochs: int = 30,
        calibrate: bool = True,
        class_weight: str | dict[Any, float] | None = None,
        device: str = "auto",
        random_state: int = 42,
        verbose: bool = False,
    ) -> None:
        self.ordered = ordered
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_fusion = n_fusion
        self.tabm_k = tabm_k
        self.hidden_dim = hidden_dim
        self.ple_n_bins = ple_n_bins
        self.dropout = dropout
        self.use_summary_skip = use_summary_skip
        self.missing_robust = missing_robust
        self.sensor_drop_prob = sensor_drop_prob
        self.jepa_weight = jepa_weight
        self.aux_recon_weight = aux_recon_weight
        self.sigreg_weight = sigreg_weight
        self.loss_fn = loss_fn
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.val_fraction = val_fraction
        self.enable_ood = enable_ood
        self.ood_epochs = ood_epochs
        self.calibrate = calibrate
        self.class_weight = class_weight
        self.device = device
        self.random_state = random_state
        self.verbose = verbose

    def _check_fitted(self) -> None:
        if not getattr(self, "is_fitted_", False) or getattr(self, "net_", None) is None:
            raise RuntimeError(f"{self.__class__.__name__} must be fitted before calling this method.")

    def _resolve_hyperparams(self, n_fit: int, has_unlabeled: bool) -> dict[str, Any]:
        small = n_fit < 800
        if self.jepa_weight == "auto":
            j_hi = 0.12 if has_unlabeled else 0.06
            j_lo = 0.025 if has_unlabeled else 0.01
        else:
            j_hi = float(self.jepa_weight)
            j_lo = j_hi * 0.20
        epochs = (90 if small else 80) if self.epochs == "auto" else int(self.epochs)
        if self.batch_size == "auto":
            bs = min(64, max(8, n_fit // 6)) if small else min(128, max(16, n_fit // 12))
        else:
            bs = min(int(self.batch_size), max(4, n_fit))
        patience = (20 if small else 18) if self.patience == "auto" else int(self.patience)
        return {
            "jepa_hi": j_hi,
            "jepa_lo": j_lo,
            "epochs": epochs,
            "batch_size": bs,
            "patience": patience,
        }

    def _compute_class_weights_tensor(self, y_int: np.ndarray, device: torch.device) -> torch.Tensor | None:
        if self._task_hint != "classification" or self.class_weight is None:
            return None
        n_cls = self.preprocessor_.n_classes_
        counts = np.bincount(y_int, minlength=n_cls).astype(np.float64)
        if self.class_weight == "balanced":
            w = len(y_int) / (n_cls * np.maximum(counts, 1.0))
            return torch.tensor(w, dtype=torch.float32, device=device)
        if isinstance(self.class_weight, dict):
            assert self.preprocessor_.classes_ is not None
            w = np.ones(n_cls, dtype=np.float32)
            for i, cls_label in enumerate(self.preprocessor_.classes_):
                if cls_label in self.class_weight:
                    w[i] = float(self.class_weight[cls_label])
            return torch.tensor(w, dtype=torch.float32, device=device)
        raise ValueError(f"Unsupported class_weight={self.class_weight!r}.")

    def _supervised_loss(
        self,
        out_k: torch.Tensor,  # (B, K, out_dim)
        y_b: torch.Tensor,
        sw_b: torch.Tensor | None = None,
        cls_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, K, out_dim = out_k.shape
        if self._task_hint == "classification":
            logits_flat = out_k.reshape(B * K, out_dim)
            y_rep = y_b.unsqueeze(1).expand(B, K).reshape(B * K)
            per_ex = F.cross_entropy(logits_flat, y_rep, weight=cls_w, reduction="none").reshape(B, K).mean(dim=1)
        else:
            preds = out_k.squeeze(-1)  # (B, K)
            tgt = y_b.unsqueeze(1).expand(B, K)
            if self.loss_fn in ("mae", "l1", "huber"):
                per_ex = F.smooth_l1_loss(preds, tgt, beta=0.15, reduction="none").mean(dim=1)
            else:
                per_ex = F.mse_loss(preds, tgt, reduction="none").mean(dim=1)

        if sw_b is not None:
            return (per_ex * sw_b).sum() / sw_b.sum().clamp_min(1e-8)
        return per_ex.mean()

    @torch.no_grad()
    def _predict_raw_tensors(
        self,
        net: SetTabJEPANet,
        t_dict: dict[str, torch.Tensor],
        raw_np: dict[str, np.ndarray] | None = None,
        *,
        use_contextual_impute: bool = False,
        batch_size: int = 256,
    ) -> tuple[np.ndarray, np.ndarray]:
        net.eval()
        device = t_dict["X_global"].device
        N = int(t_dict["X_global"].shape[0])
        eff_t = t_dict

        # Zero-shot 1-step contextual JEPA+Aux imputation when unexpected NaNs appear at test time
        if (
            use_contextual_impute
            and not self.missing_robust
            and self.aux_recon_weight > 0.0
            and bool(t_dict["c_missing"].any().item())
        ):
            Xc_imp = t_dict["X_child"].clone()
            for s in range(0, N, batch_size):
                e = min(s + batch_size, N)
                h_f, h_g, h_c, _ = net.encoder(
                    t_dict["X_global"][s:e],
                    t_dict["X_child"][s:e],
                    t_dict["child_mask"][s:e],
                    t_dict["child_pos"][s:e],
                    t_dict["child_weights"][s:e],
                    X_summary=None,
                    g_feat_mask=t_dict["g_missing"][s:e],
                    c_feat_mask=t_dict["c_missing"][s:e],
                    hide_summary=True,
                )
                _, _, pred_cells = net.predictor.predict_tokens(h_f, h_g, h_c, t_dict["child_mask"][s:e])
                cm = t_dict["c_missing"][s:e]
                Xc_imp[s:e] = torch.where(cm, pred_cells.clamp(-8.0, 8.0), t_dict["X_child"][s:e])

            eff_t = dict(t_dict)
            eff_t["X_child"] = Xc_imp
            eff_t["c_missing"] = torch.zeros_like(t_dict["c_missing"])
            if self.use_summary_skip and raw_np is not None:
                c_std = self.preprocessor_.c_codec_["stds"]
                c_mu = self.preprocessor_.c_codec_["means"]
                imp_raw = Xc_imp.cpu().numpy() * c_std[None, None, :] + c_mu[None, None, :]
                filled_raw = np.where(np.isfinite(raw_np["X_child_raw"]), raw_np["X_child_raw"], imp_raw)
                filled_raw = filled_raw * raw_np["child_mask"][:, :, None].astype(np.float32)
                w_sum = raw_np["child_weights"] if self.preprocessor_.has_weights_ else None
                S_imp = compute_compact_summaries(
                    filled_raw.astype(np.float32), raw_np["child_mask"], w_sum, self.ordered
                )
                S_s = np.clip((S_imp - self.preprocessor_.s_mean_) / self.preprocessor_.s_std_, -10.0, 10.0)
                eff_t["X_summary"] = torch.tensor(S_s, dtype=torch.float32, device=device)

        mean_parts, std_parts = [], []
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            out_k = net(
                eff_t["X_global"][s:e],
                eff_t["X_child"][s:e],
                eff_t["child_mask"][s:e],
                eff_t["child_pos"][s:e],
                eff_t["child_weights"][s:e],
                X_summary=eff_t["X_summary"][s:e],
                g_missing=eff_t["g_missing"][s:e],
                c_missing=eff_t["c_missing"][s:e],
            )  # (b, K, out_dim)
            if self._task_hint == "classification":
                probs_k = F.softmax(out_k, dim=-1)  # (b, K, C)
                mean_parts.append(probs_k.mean(dim=1).cpu().numpy())
                std_parts.append(probs_k.std(dim=1).mean(dim=-1).cpu().numpy())
            else:
                preds_k = out_k.squeeze(-1)  # (b, K)
                mean_parts.append(preds_k.mean(dim=1).cpu().numpy())
                std_parts.append(preds_k.std(dim=1).cpu().numpy())
        return np.concatenate(mean_parts, axis=0), np.concatenate(std_parts, axis=0)

    def _fit_core(
        self,
        X: Any,
        y: Any,
        *,
        X_global: Any | None = None,
        child_mask: Any | None = None,
        child_weights: Any | None = None,
        child_pos: Any | None = None,
        sample_weight: Any | None = None,
        X_unlabeled: Any | None = None,
        X_global_unlabeled: Any | None = None,
        child_mask_unlabeled: Any | None = None,
        child_weights_unlabeled: Any | None = None,
        child_pos_unlabeled: Any | None = None,
        eval_set: tuple[Any, ...] | None = None,
    ) -> "BaseTabJEPASet":
        t0 = time.time()
        device = _resolve_device(self.device)
        self.device_ = device
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)
        rng = np.random.default_rng(self.random_state)

        batch_all = normalize_set_inputs(
            X, X_global=X_global, child_mask=child_mask, child_weights=child_weights, child_pos=child_pos
        )
        y_arr = np.asarray(y)
        if len(y_arr) != batch_all.X_global.shape[0]:
            raise ValueError(f"y length ({len(y_arr)}) != number of samples ({batch_all.X_global.shape[0]}).")
        sw_arr = (
            np.asarray(sample_weight, dtype=np.float32) if sample_weight is not None else None
        )

        # Split train / val strictly without leakage
        if eval_set is not None:
            if len(eval_set) == 2:
                va_batch = normalize_set_inputs(eval_set[0])
                y_va_raw = np.asarray(eval_set[1])
            elif len(eval_set) == 3:
                va_batch = normalize_set_inputs(eval_set[1], X_global=eval_set[0])
                y_va_raw = np.asarray(eval_set[2])
            else:
                raise ValueError("eval_set must be (X_val, y_val) or (X_global_val, X_child_val, y_val).")
            tr_batch = batch_all
            y_tr_raw = y_arr
            sw_tr = sw_arr
        else:
            n_all = batch_all.X_global.shape[0]
            idx_all = np.arange(n_all)
            strat = y_arr if self._task_hint == "classification" and np.min(np.bincount(np.unique(y_arr, return_inverse=True)[1])) >= 2 else None
            tr_idx, va_idx = train_test_split(
                idx_all,
                test_size=self.val_fraction,
                random_state=self.random_state,
                stratify=strat,
            )
            tr_batch = _slice_set_batch(batch_all, tr_idx)
            va_batch = _slice_set_batch(batch_all, va_idx)
            y_tr_raw = y_arr[tr_idx]
            y_va_raw = y_arr[va_idx]
            sw_tr = sw_arr[tr_idx] if sw_arr is not None else None

        # Optional unlabeled 3D data for live JEPA co-training & OOD
        unlab_batch: SetBatchArrays | None = None
        if X_unlabeled is not None:
            unlab_batch = normalize_set_inputs(
                X_unlabeled,
                X_global=X_global_unlabeled,
                child_mask=child_mask_unlabeled,
                child_weights=child_weights_unlabeled,
                child_pos=child_pos_unlabeled,
            )

        # Fit preprocessor strictly on training batches (+ unlabeled input distribution)
        prep_fit_batch = _concat_set_batches(tr_batch, unlab_batch) if unlab_batch is not None else tr_batch
        self.preprocessor_ = SetTabularPreprocessor(
            ordered=self.ordered, n_bins=self.ple_n_bins, task=self._task_hint
        ).fit(prep_fit_batch, y=y_tr_raw)
        if self._task_hint == "classification":
            self.classes_ = self.preprocessor_.classes_

        self.d_global_ = self.preprocessor_.d_global_
        self.d_child_ = self.preprocessor_.d_child_
        self.d_summary_ = self.preprocessor_.d_summary_
        self.out_dim_ = self.preprocessor_.n_classes_ if self._task_hint == "classification" else 1

        tr_np = self.preprocessor_.transform(tr_batch)
        va_np = self.preprocessor_.transform(va_batch)
        tr_t = _to_tensors(tr_np, device)
        va_t = _to_tensors(va_np, device)

        y_tr_enc = self.preprocessor_.transform_target(y_tr_raw)
        y_va_enc = self.preprocessor_.transform_target(y_va_raw)
        y_tr_t = torch.tensor(
            y_tr_enc, dtype=torch.long if self._task_hint == "classification" else torch.float32, device=device
        )
        sw_tr_t = torch.tensor(sw_tr, dtype=torch.float32, device=device) if sw_tr is not None else None
        cls_w_t = self._compute_class_weights_tensor(y_tr_enc, device)

        # Pool of SSL tensors (labeled train + optional unlabeled)
        if unlab_batch is not None:
            ssl_np = self.preprocessor_.transform(_concat_set_batches(tr_batch, unlab_batch))
            ssl_t = _to_tensors(ssl_np, device)
        else:
            ssl_t = tr_t
        n_ssl = int(ssl_t["X_global"].shape[0])
        n_lab = int(tr_t["X_global"].shape[0])

        hp = self._resolve_hyperparams(n_lab, has_unlabeled=unlab_batch is not None)
        self.resolved_hyperparams_ = hp

        net = SetTabJEPANet(
            d_global=self.d_global_,
            d_child=self.d_child_,
            d_summary=self.d_summary_,
            g_edges=self.preprocessor_.g_edges_,
            c_edges=self.preprocessor_.c_edges_,
            out_dim=self.out_dim_,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            n_fusion=self.n_fusion,
            tabm_k=self.tabm_k,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
            ordered=self.ordered,
            has_weights=self.preprocessor_.has_weights_,
            use_summary_skip=self.use_summary_skip,
        ).to(device)

        opt_params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(opt_params, lr=self.lr, weight_decay=self.weight_decay)
        bs = hp["batch_size"]
        epochs = hp["epochs"]
        total_steps = max(1, epochs * max(1, math.ceil(n_lab / bs)))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        no_improve = 0
        step_i = 0

        for ep in range(epochs):
            net.train()
            perm = rng.permutation(n_lab)
            prog = ep / max(1, epochs - 1)
            ramp = min(1.0, (ep + 1) / 5.0)
            jepa_w = ramp * (
                hp["jepa_lo"] + 0.5 * (hp["jepa_hi"] - hp["jepa_lo"]) * (1.0 + math.cos(math.pi * prog))
            )

            for s in range(0, n_lab, bs):
                b = perm[s : s + bs]
                if len(b) < 2:
                    continue
                b_t = torch.tensor(b, dtype=torch.long, device=device)
                opt.zero_grad(set_to_none=True)

                cm_b = tr_t["c_missing"][b_t]
                if self.missing_robust and self.sensor_drop_prob > 0.0 and rng.random() < 0.5:
                    drop_m = (
                        torch.rand_like(tr_t["X_child"][b_t]) < self.sensor_drop_prob
                    ) & tr_t["child_mask"][b_t].unsqueeze(-1)
                    cm_b = cm_b | drop_m

                out_k = net(
                    tr_t["X_global"][b_t],
                    tr_t["X_child"][b_t],
                    tr_t["child_mask"][b_t],
                    tr_t["child_pos"][b_t],
                    tr_t["child_weights"][b_t],
                    X_summary=tr_t["X_summary"][b_t],
                    g_missing=tr_t["g_missing"][b_t],
                    c_missing=cm_b,
                )
                loss = self._supervised_loss(
                    out_k, y_tr_t[b_t], sw_tr_t[b_t] if sw_tr_t is not None else None, cls_w_t
                )

                if jepa_w > 0.0:
                    if unlab_batch is not None:
                        u_idx = rng.integers(0, n_ssl, size=min(bs, n_ssl))
                        u_t = torch.tensor(u_idx, dtype=torch.long, device=device)
                        src = ssl_t
                    else:
                        u_t = b_t
                        src = tr_t
                    loss_ssl = net.compute_ssl_loss(
                        src["X_global"][u_t],
                        src["X_child"][u_t],
                        src["child_mask"][u_t],
                        src["child_pos"][u_t],
                        src["child_weights"][u_t],
                        g_missing=src["g_missing"][u_t],
                        c_missing=src["c_missing"][u_t],
                        sigreg_weight=self.sigreg_weight,
                        aux_recon_weight=self.aux_recon_weight,
                    )
                    loss = loss + jepa_w * loss_ssl

                loss.backward()
                torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
                opt.step()
                sched.step()
                step_i += 1
                if jepa_w > 0.0:
                    ema_m = 0.985 + 0.013 * min(1.0, step_i / total_steps)
                    net.update_ema(ema_m)

            # Validation loss for early stopping
            va_mean, _ = self._predict_raw_tensors(net, va_t, va_np, use_contextual_impute=False)
            if self._task_hint == "classification":
                probs_clip = np.clip(va_mean, 1e-7, 1.0 - 1e-7)
                vloss = float(-np.mean(np.log(probs_clip[np.arange(len(y_va_enc)), y_va_enc])))
            else:
                if self.loss_fn in ("mae", "l1"):
                    vloss = float(np.mean(np.abs(va_mean - y_va_enc)))
                else:
                    vloss = float(np.sqrt(np.mean((va_mean - y_va_enc) ** 2)))

            if vloss < best_val_loss - 1e-5:
                best_val_loss = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= hp["patience"] and ep >= min(25, epochs // 2):
                    break

        if best_state is not None:
            net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        net.eval()
        self.net_ = net
        self.val_loss_ = float(best_val_loss)

        # Calibration (Temperature Scaling + Split Conformal)
        va_mean, va_std = self._predict_raw_tensors(net, va_t, va_np, use_contextual_impute=False)
        self.temperature_ = 1.0
        self.conformal_scores_: np.ndarray | None = None
        self.conformal_adaptive_ = False
        if self.calibrate and len(y_va_enc) >= 10:
            if self._task_hint == "classification":
                self.temperature_ = float(fit_temperature_scaling(va_mean, y_va_enc))
                cal_probs = apply_temperature(va_mean, self.temperature_)
                self.conformal_scores_ = compute_conformal_cls_scores(cal_probs, y_va_enc)
            else:
                y_va_pred_raw = self.preprocessor_.inverse_transform_target(va_mean)
                y_va_std_raw = (va_std * self.preprocessor_.y_std_).astype(np.float32)
                use_adapt = bool(np.median(y_va_std_raw) > 1e-5)
                self.conformal_adaptive_ = use_adapt
                self.conformal_scores_ = compute_conformal_reg_scores(
                    y_va_raw.astype(np.float32),
                    y_va_pred_raw,
                    y_va_std_raw if use_adapt else None,
                )

        # Optional dedicated untouched Pure-SSL Hybrid OOD backbone
        self.ood_net_: SetTabJEPANet | None = None
        self.ood_stats_: dict[str, np.ndarray] | None = None
        if self.enable_ood:
            self.ood_net_, self.ood_stats_ = pretrain_set_ood_backbone(
                d_global=self.d_global_,
                d_child=self.d_child_,
                d_summary=self.d_summary_,
                g_edges=self.preprocessor_.g_edges_,
                c_edges=self.preprocessor_.c_edges_,
                tr_tensors=ssl_t,
                d_model=self.d_model,
                n_heads=self.n_heads,
                n_layers=self.n_layers,
                n_fusion=self.n_fusion,
                ordered=self.ordered,
                has_weights=self.preprocessor_.has_weights_,
                epochs=self.ood_epochs,
                batch_size=bs,
                lr=self.lr,
                seed=self.random_state,
                device=device,
            )

        self.train_time_sec_ = float(time.time() - t0)
        self.is_fitted_ = True
        return self

    # -----------------------------------------------------------------------
    # Self-Supervised Superpowers: OOD, Embeddings, Health, Explain, Save/Load
    # -----------------------------------------------------------------------

    def fit_ood(
        self,
        X: Any,
        *,
        X_global: Any | None = None,
        child_mask: Any | None = None,
        child_weights: Any | None = None,
        child_pos: Any | None = None,
        epochs: int | None = None,
    ) -> "BaseTabJEPASet":
        """Lazily train the dedicated untouched Pure-SSL Hybrid OOD detector (zero labels)."""
        self._check_fitted()
        batch = normalize_set_inputs(
            X, X_global=X_global, child_mask=child_mask, child_weights=child_weights, child_pos=child_pos
        )
        t_dict = _to_tensors(self.preprocessor_.transform(batch), self.device_)
        self.ood_net_, self.ood_stats_ = pretrain_set_ood_backbone(
            d_global=self.d_global_,
            d_child=self.d_child_,
            d_summary=self.d_summary_,
            g_edges=self.preprocessor_.g_edges_,
            c_edges=self.preprocessor_.c_edges_,
            tr_tensors=t_dict,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            n_fusion=self.n_fusion,
            ordered=self.ordered,
            has_weights=self.preprocessor_.has_weights_,
            epochs=int(epochs) if epochs is not None else self.ood_epochs,
            batch_size=int(self.resolved_hyperparams_.get("batch_size", 128)),
            lr=self.lr,
            seed=self.random_state,
            device=self.device_,
        )
        return self

    def ood_score(
        self,
        X: Any,
        *,
        X_global: Any | None = None,
        child_mask: Any | None = None,
        child_weights: Any | None = None,
        child_pos: Any | None = None,
        mode: str = "hybrid",
        return_lot_scores: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Compute zero-label Hybrid OOD scores (`higher = more anomalous`).

        Set `return_lot_scores=True` to receive `(batch_scores [N], lot_scores [N, L])`
        for pinpointing individual faulty child lots inside each anomalous batch.
        """
        self._check_fitted()
        if self.ood_net_ is None or self.ood_stats_ is None:
            raise RuntimeError(
                "Zero-label OOD detector is not fitted. Initialize with `enable_ood=True` "
                "or call `model.fit_ood(X_train, X_global=...)` first."
            )
        batch = normalize_set_inputs(
            X, X_global=X_global, child_mask=child_mask, child_weights=child_weights, child_pos=child_pos
        )
        t_dict = _to_tensors(self.preprocessor_.transform(batch), self.device_)
        b_scores, l_scores = self.ood_net_.score_hybrid_ood(
            t_dict["X_global"],
            t_dict["X_child"],
            t_dict["child_mask"],
            t_dict["child_pos"],
            t_dict["child_weights"],
            self.ood_stats_,
            mode=mode,
        )
        if return_lot_scores:
            return b_scores, l_scores
        return b_scores

    @torch.no_grad()
    def encode(
        self,
        X: Any,
        *,
        X_global: Any | None = None,
        child_mask: Any | None = None,
        child_weights: Any | None = None,
        child_pos: Any | None = None,
        batch_size: int = 256,
    ) -> np.ndarray:
        """Extract PNA-pooled 3D Set/Sequence latent embeddings `(N, D_embed)`."""
        self._check_fitted()
        batch = normalize_set_inputs(
            X, X_global=X_global, child_mask=child_mask, child_weights=child_weights, child_pos=child_pos
        )
        t_dict = _to_tensors(self.preprocessor_.transform(batch), self.device_)
        self.net_.eval()
        N = int(t_dict["X_global"].shape[0])
        parts = []
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            emb = self.net_.encode_batch(
                t_dict["X_global"][s:e],
                t_dict["X_child"][s:e],
                t_dict["child_mask"][s:e],
                t_dict["child_pos"][s:e],
                t_dict["child_weights"][s:e],
                X_summary=t_dict["X_summary"][s:e],
                g_missing=t_dict["g_missing"][s:e],
                c_missing=t_dict["c_missing"][s:e],
            )
            parts.append(emb.cpu().numpy())
        return np.concatenate(parts, axis=0).astype(np.float32)

    def representation_health(
        self,
        X: Any,
        *,
        X_global: Any | None = None,
        child_mask: Any | None = None,
        child_weights: Any | None = None,
        child_pos: Any | None = None,
    ) -> dict[str, float]:
        """Inspect fusion-token dead dimensions, std, RankMe, and amplitude-gated RankMe."""
        self._check_fitted()
        batch = normalize_set_inputs(
            X, X_global=X_global, child_mask=child_mask, child_weights=child_weights, child_pos=child_pos
        )
        t_dict = _to_tensors(self.preprocessor_.transform(batch), self.device_)
        n_h = min(512, int(t_dict["X_global"].shape[0]))
        return self.net_.representation_health(
            t_dict["X_global"][:n_h],
            t_dict["X_child"][:n_h],
            t_dict["child_mask"][:n_h],
            t_dict["child_pos"][:n_h],
            t_dict["child_weights"][:n_h],
            X_summary=t_dict["X_summary"][:n_h],
        )

    def explain_config(self) -> str:
        """Human-readable summary of the resolved 3D Set/Sequence TabJEPA configuration."""
        self._check_fitted()
        mode_str = "Ordered Sequence (Causal GRU + Continuous PosEnc)" if self.ordered else "Unordered Set (Permutation-Invariant)"
        lines = [
            f"{self.__class__.__name__} ({mode_str})",
            f"  Schema: d_global={self.d_global_}, d_child={self.d_child_}, has_weights={self.preprocessor_.has_weights_}",
            f"  Architecture: d_model={self.d_model}, n_layers={self.n_layers}, n_heads={self.n_heads}, tabm_k={self.tabm_k}, summary_skip={self.use_summary_skip}",
            f"  SSL / Missingness: jepa_hi={self.resolved_hyperparams_['jepa_hi']:.3f}, aux_recon={self.aux_recon_weight}, missing_robust={self.missing_robust}",
            f"  OOD Detector: {'fitted (Hybrid+SIGReg)' if self.ood_net_ is not None else 'disabled (call fit_ood() to enable)'}",
            f"  Validation loss: {self.val_loss_:.4f} | Train time: {self.train_time_sec_:.2f}s",
        ]
        return "\n".join(lines)

    def save_model(self, path: str | Path) -> Path:
        """Serialize the fitted 3D Set/Sequence model to a single `.tjepa` file (`format_version=6`)."""
        self._check_fitted()
        out_path = Path(path)
        ood_blob = None
        if self.ood_net_ is not None and self.ood_stats_ is not None:
            ood_blob = {
                "ood_net_state": {k: v.cpu() for k, v in self.ood_net_.state_dict().items()},
                "ood_stats": dict(self.ood_stats_),
            }
        blob = {
            "format_version": 6,
            "estimator_class": self.__class__.__name__,
            "init_params": self.get_params(),
            "preprocessor": self.preprocessor_.state_dict(),
            "d_global": int(self.d_global_),
            "d_child": int(self.d_child_),
            "d_summary": int(self.d_summary_),
            "out_dim": int(self.out_dim_),
            "resolved_hyperparams": dict(self.resolved_hyperparams_),
            "net_state": {k: v.cpu() for k, v in self.net_.state_dict().items()},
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
    def load_model(cls, path: str | Path, device: str = "auto") -> "BaseTabJEPASet":
        """Load a saved 3D Set/Sequence `.tjepa` checkpoint (`format_version=6`)."""
        dev = _resolve_device(device)
        blob = torch.load(path, map_location=dev, weights_only=False)
        if int(blob.get("format_version", 0)) != 6:
            raise ValueError(
                f"Expected 3D Set/Sequence format_version=6, got {blob.get('format_version')!r}."
            )
        target_cls = cls
        if cls is BaseTabJEPASet:
            cname = blob.get("estimator_class")
            if cname == "TabJEPASetClassifier":
                target_cls = TabJEPASetClassifier
            elif cname == "TabJEPASetRegressor":
                target_cls = TabJEPASetRegressor

        params = dict(blob["init_params"])
        params["device"] = str(dev)
        est = target_cls(**params)
        est.device_ = dev
        est.preprocessor_ = SetTabularPreprocessor.from_state_dict(blob["preprocessor"])
        if est.preprocessor_.classes_ is not None:
            est.classes_ = est.preprocessor_.classes_
        est.d_global_ = int(blob["d_global"])
        est.d_child_ = int(blob["d_child"])
        est.d_summary_ = int(blob["d_summary"])
        est.out_dim_ = int(blob["out_dim"])
        est.resolved_hyperparams_ = dict(blob.get("resolved_hyperparams", {}))

        net = SetTabJEPANet(
            d_global=est.d_global_,
            d_child=est.d_child_,
            d_summary=est.d_summary_,
            g_edges=est.preprocessor_.g_edges_,
            c_edges=est.preprocessor_.c_edges_,
            out_dim=est.out_dim_,
            d_model=est.d_model,
            n_heads=est.n_heads,
            n_layers=est.n_layers,
            n_fusion=est.n_fusion,
            tabm_k=est.tabm_k,
            hidden_dim=est.hidden_dim,
            dropout=est.dropout,
            ordered=est.ordered,
            has_weights=est.preprocessor_.has_weights_,
            use_summary_skip=est.use_summary_skip,
        ).to(dev)
        net.load_state_dict({k: v.to(dev) for k, v in blob["net_state"].items()})
        net.eval()
        est.net_ = net

        est.val_loss_ = float(blob["val_loss"])
        est.temperature_ = float(blob.get("temperature", 1.0))
        est.conformal_scores_ = blob.get("conformal_scores")
        est.conformal_adaptive_ = bool(blob.get("conformal_adaptive", False))
        est.train_time_sec_ = float(blob.get("train_time_sec", 0.0))

        ood_blob = blob.get("ood_snapshot")
        if ood_blob is not None:
            ood_net = SetTabJEPANet(
                d_global=est.d_global_,
                d_child=est.d_child_,
                d_summary=est.d_summary_,
                g_edges=est.preprocessor_.g_edges_,
                c_edges=est.preprocessor_.c_edges_,
                out_dim=1,
                d_model=est.d_model,
                n_heads=est.n_heads,
                n_layers=est.n_layers,
                n_fusion=est.n_fusion,
                tabm_k=4,
                hidden_dim=64,
                dropout=0.05,
                ordered=est.ordered,
                has_weights=est.preprocessor_.has_weights_,
                use_summary_skip=False,
            ).to(dev)
            ood_net.load_state_dict({k: v.to(dev) for k, v in ood_blob["ood_net_state"].items()})
            ood_net.eval()
            est.ood_net_ = ood_net
            est.ood_stats_ = {k: np.asarray(v, dtype=np.float32) for k, v in ood_blob["ood_stats"].items()}
        else:
            est.ood_net_ = None
            est.ood_stats_ = None

        est.is_fitted_ = True
        return est


class TabJEPASetRegressor(RegressorMixin, BaseTabJEPASet):
    """3D Set and Sequence Tabular Regressor (`ordered=False` for sets, `ordered=True` for sequences)."""

    _task_hint = "regression"

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        X_global: Any | None = None,
        child_mask: Any | None = None,
        child_weights: Any | None = None,
        child_pos: Any | None = None,
        sample_weight: Any | None = None,
        X_unlabeled: Any | None = None,
        X_global_unlabeled: Any | None = None,
        child_mask_unlabeled: Any | None = None,
        child_weights_unlabeled: Any | None = None,
        child_pos_unlabeled: Any | None = None,
        eval_set: tuple[Any, ...] | None = None,
    ) -> "TabJEPASetRegressor":
        self._fit_core(
            X,
            y,
            X_global=X_global,
            child_mask=child_mask,
            child_weights=child_weights,
            child_pos=child_pos,
            sample_weight=sample_weight,
            X_unlabeled=X_unlabeled,
            X_global_unlabeled=X_global_unlabeled,
            child_mask_unlabeled=child_mask_unlabeled,
            child_weights_unlabeled=child_weights_unlabeled,
            child_pos_unlabeled=child_pos_unlabeled,
            eval_set=eval_set,
        )
        return self

    def predict(
        self,
        X: Any,
        *,
        X_global: Any | None = None,
        child_mask: Any | None = None,
        child_weights: Any | None = None,
        child_pos: Any | None = None,
        return_std: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        self._check_fitted()
        batch = normalize_set_inputs(
            X, X_global=X_global, child_mask=child_mask, child_weights=child_weights, child_pos=child_pos
        )
        np_d = self.preprocessor_.transform(batch)
        t_dict = _to_tensors(np_d, self.device_)
        mean_n, std_n = self._predict_raw_tensors(
            self.net_, t_dict, np_d, use_contextual_impute=True
        )
        y_pred = self.preprocessor_.inverse_transform_target(mean_n)
        if not return_std:
            return y_pred
        y_std = (std_n * self.preprocessor_.y_std_).astype(np.float32)
        return y_pred, y_std

    def predict_uncertainty(
        self,
        X: Any,
        *,
        X_global: Any | None = None,
        child_mask: Any | None = None,
        child_weights: Any | None = None,
        child_pos: Any | None = None,
    ) -> np.ndarray:
        _, y_std = self.predict(
            X,
            X_global=X_global,
            child_mask=child_mask,
            child_weights=child_weights,
            child_pos=child_pos,
            return_std=True,
        )
        return y_std

    def predict_interval(
        self,
        X: Any,
        *,
        X_global: Any | None = None,
        child_mask: Any | None = None,
        child_weights: Any | None = None,
        child_pos: Any | None = None,
        alpha: float = 0.10,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Adaptive Split Conformal prediction intervals `(y_pred, lower, upper)` at `1 - alpha` coverage."""
        self._check_fitted()
        if self.conformal_scores_ is None:
            raise RuntimeError("Conformal calibration scores are unavailable (fit with calibrate=True).")
        y_pred, y_std = self.predict(
            X,
            X_global=X_global,
            child_mask=child_mask,
            child_weights=child_weights,
            child_pos=child_pos,
            return_std=True,
        )
        q = conformal_quantile(self.conformal_scores_, alpha=alpha)
        if self.conformal_adaptive_:
            half = (q * np.maximum(y_std.astype(np.float64), 1e-4)).astype(np.float32)
        else:
            half = np.full_like(y_pred, q, dtype=np.float32)
        return y_pred, (y_pred - half).astype(np.float32), (y_pred + half).astype(np.float32)


class TabJEPASetClassifier(ClassifierMixin, BaseTabJEPASet):
    """3D Set and Sequence Tabular Classifier (`ordered=False` for sets, `ordered=True` for sequences)."""

    _task_hint = "classification"

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        X_global: Any | None = None,
        child_mask: Any | None = None,
        child_weights: Any | None = None,
        child_pos: Any | None = None,
        sample_weight: Any | None = None,
        X_unlabeled: Any | None = None,
        X_global_unlabeled: Any | None = None,
        child_mask_unlabeled: Any | None = None,
        child_weights_unlabeled: Any | None = None,
        child_pos_unlabeled: Any | None = None,
        eval_set: tuple[Any, ...] | None = None,
    ) -> "TabJEPASetClassifier":
        self._fit_core(
            X,
            y,
            X_global=X_global,
            child_mask=child_mask,
            child_weights=child_weights,
            child_pos=child_pos,
            sample_weight=sample_weight,
            X_unlabeled=X_unlabeled,
            X_global_unlabeled=X_global_unlabeled,
            child_mask_unlabeled=child_mask_unlabeled,
            child_weights_unlabeled=child_weights_unlabeled,
            child_pos_unlabeled=child_pos_unlabeled,
            eval_set=eval_set,
        )
        return self

    def predict_proba(
        self,
        X: Any,
        *,
        X_global: Any | None = None,
        child_mask: Any | None = None,
        child_weights: Any | None = None,
        child_pos: Any | None = None,
    ) -> np.ndarray:
        self._check_fitted()
        batch = normalize_set_inputs(
            X, X_global=X_global, child_mask=child_mask, child_weights=child_weights, child_pos=child_pos
        )
        np_d = self.preprocessor_.transform(batch)
        t_dict = _to_tensors(np_d, self.device_)
        probs, _ = self._predict_raw_tensors(self.net_, t_dict, np_d, use_contextual_impute=True)
        return apply_temperature(probs, getattr(self, "temperature_", 1.0))

    def predict(
        self,
        X: Any,
        *,
        X_global: Any | None = None,
        child_mask: Any | None = None,
        child_weights: Any | None = None,
        child_pos: Any | None = None,
    ) -> np.ndarray:
        probs = self.predict_proba(
            X, X_global=X_global, child_mask=child_mask, child_weights=child_weights, child_pos=child_pos
        )
        return self.preprocessor_.inverse_transform_target(np.argmax(probs, axis=1))

    def predict_uncertainty(
        self,
        X: Any,
        *,
        X_global: Any | None = None,
        child_mask: Any | None = None,
        child_weights: Any | None = None,
        child_pos: Any | None = None,
    ) -> np.ndarray:
        self._check_fitted()
        batch = normalize_set_inputs(
            X, X_global=X_global, child_mask=child_mask, child_weights=child_weights, child_pos=child_pos
        )
        np_d = self.preprocessor_.transform(batch)
        t_dict = _to_tensors(np_d, self.device_)
        _, std_p = self._predict_raw_tensors(self.net_, t_dict, np_d, use_contextual_impute=True)
        return std_p.astype(np.float32)

    def predict_set(
        self,
        X: Any,
        *,
        X_global: Any | None = None,
        child_mask: Any | None = None,
        child_weights: Any | None = None,
        child_pos: Any | None = None,
        alpha: float = 0.10,
    ) -> list[np.ndarray]:
        """Split Conformal (LAC) prediction sets with finite-sample `1 - alpha` coverage guarantee."""
        self._check_fitted()
        if self.conformal_scores_ is None:
            raise RuntimeError("Conformal calibration scores are unavailable (fit with calibrate=True).")
        probs = self.predict_proba(
            X, X_global=X_global, child_mask=child_mask, child_weights=child_weights, child_pos=child_pos
        )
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
