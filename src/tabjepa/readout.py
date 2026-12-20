"""Downstream supervised readouts (Frozen MLP, fp32 LP-FT, LP-FT+RawSkip, Hybrid JEPA-Boost)."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import TruncatedSVD
from torch.utils.data import DataLoader, TensorDataset

from tabjepa.architecture import FineTuneTabJEPA, TabularJEPAEncoder, TabularMLP
from tabjepa.config import ResolvedConfig
from tabjepa.pretrain import extract_embeddings, set_all_seeds


def _make_loss_and_targets(
    y_train: np.ndarray, y_val: np.ndarray, task_type: str, n_classes: int
) -> tuple[torch.Tensor, torch.Tensor, int, nn.Module]:
    if task_type == "multiclass":
        return (
            torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64)),
            torch.from_numpy(np.ascontiguousarray(y_val, dtype=np.int64)),
            int(n_classes),
            nn.CrossEntropyLoss(reduction="none"),
        )
    elif task_type == "binary":
        return (
            torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(y_val, dtype=np.float32)),
            1,
            nn.BCEWithLogitsLoss(reduction="none"),
        )
    else:  # regression
        return (
            torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(y_val, dtype=np.float32)),
            1,
            nn.MSELoss(reduction="none"),
        )


def _weighted_reduce(per_sample: torch.Tensor, wb: torch.Tensor | None) -> torch.Tensor:
    if wb is None:
        return per_sample.mean()
    return (per_sample * wb).sum() / wb.sum().clamp_min(1e-8)


def _prep_weights(
    w_tr: np.ndarray | None, w_va: np.ndarray | None, n_tr: int, n_va: int
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    t_tr = (
        torch.from_numpy(np.ascontiguousarray(w_tr, dtype=np.float32))
        if w_tr is not None
        else None
    )
    t_va = (
        torch.from_numpy(np.ascontiguousarray(w_va, dtype=np.float32))
        if w_va is not None
        else None
    )
    if t_tr is not None and len(t_tr) != n_tr:
        raise ValueError(f"sample_weight_tr length {len(t_tr)} != n_train {n_tr}")
    if t_va is not None and len(t_va) != n_va:
        raise ValueError(f"sample_weight_va length {len(t_va)} != n_val {n_va}")
    return t_tr, t_va


def fit_frozen_mlp(
    emb_tr: np.ndarray,
    y_tr: np.ndarray,
    emb_va: np.ndarray,
    y_va: np.ndarray,
    task_type: str,
    n_classes: int,
    cfg: ResolvedConfig,
    seed: int,
    device: torch.device,
    sample_weight_tr: np.ndarray | None = None,
    sample_weight_va: np.ndarray | None = None,
) -> tuple[TabularMLP, float]:
    """Train a TabularMLP head on frozen EMA target_encoder embeddings in pure float32."""
    set_all_seeds(seed)
    y_tr_t, y_va_t, out_dim, loss_fn = _make_loss_and_targets(y_tr, y_va, task_type, n_classes)
    w_tr_t, w_va_t = _prep_weights(sample_weight_tr, sample_weight_va, len(y_tr_t), len(y_va_t))

    X_tr_t = torch.from_numpy(np.ascontiguousarray(emb_tr, dtype=np.float32))
    X_va_t = torch.from_numpy(np.ascontiguousarray(emb_va, dtype=np.float32))

    model = TabularMLP(
        input_shape=tuple(emb_tr.shape[1:]),
        out_dim=out_dim,
        hidden_dim=cfg.mlp_hidden,
        n_hidden=cfg.mlp_layers,
        dropout=cfg.mlp_dropout,
    ).to(device)

    eff_bs = (
        min(cfg.batch_size, max(16, len(X_tr_t) // 4))
        if len(X_tr_t) < cfg.batch_size * 2
        else cfg.batch_size
    )
    g = torch.Generator().manual_seed(seed)
    ds = TensorDataset(X_tr_t, y_tr_t, w_tr_t) if w_tr_t is not None else TensorDataset(X_tr_t, y_tr_t)
    loader = DataLoader(
        ds,
        batch_size=eff_bs,
        shuffle=True,
        drop_last=len(X_tr_t) > eff_bs,
        generator=g,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.mlp_lr, weight_decay=cfg.mlp_weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, cfg.mlp_max_epochs * len(loader)), eta_min=0.0
    )

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0

    for _ in range(cfg.mlp_max_epochs):
        model.train()
        for bt in loader:
            if w_tr_t is not None:
                xb, yb, wb = bt
                wb = wb.to(device, non_blocking=True)
            else:
                xb, yb = bt
                wb = None
            if len(xb) < 2:
                continue
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = _weighted_reduce(loss_fn(model(xb), yb), wb)
            loss.backward()
            opt.step()
            sched.step()

        model.eval()
        vsum, wsum = 0.0, 0.0
        with torch.inference_mode():
            for st in range(0, len(X_va_t), 2048):
                xb = X_va_t[st : st + 2048].to(device)
                yb = y_va_t[st : st + 2048].to(device)
                ps = loss_fn(model(xb), yb)
                if w_va_t is not None:
                    wb = w_va_t[st : st + 2048].to(device)
                    vsum += float((ps * wb).sum().item())
                    wsum += float(wb.sum().item())
                else:
                    vsum += float(ps.sum().item())
                    wsum += float(len(xb))
        vl = vsum / max(1e-8, wsum)
        if vl < best_loss - 1e-6:
            best_loss = vl
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= cfg.mlp_patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, float(best_loss)


def fit_lp_ft(
    encoder_init: TabularJEPAEncoder,
    X_tr_jepa: np.ndarray,
    y_tr: np.ndarray,
    X_va_jepa: np.ndarray,
    y_va: np.ndarray,
    task_type: str,
    n_classes: int,
    cfg: ResolvedConfig,
    seed: int,
    device: torch.device,
    X_tr_raw: np.ndarray | None = None,
    X_va_raw: np.ndarray | None = None,
    emb_tr_cached: np.ndarray | None = None,
    emb_va_cached: np.ndarray | None = None,
    sample_weight_tr: np.ndarray | None = None,
    sample_weight_va: np.ndarray | None = None,
) -> tuple[FineTuneTabJEPA, float]:
    """Two-stage LP-FT fine-tuning strictly in float32 (eliminates bf16/fp32 drift)."""
    set_all_seeds(seed)
    enc = copy.deepcopy(encoder_init).to(device)
    y_tr_t, y_va_t, out_dim, loss_fn = _make_loss_and_targets(y_tr, y_va, task_type, n_classes)
    w_tr_t, w_va_t = _prep_weights(sample_weight_tr, sample_weight_va, len(y_tr_t), len(y_va_t))

    use_raw = X_tr_raw is not None and X_va_raw is not None
    raw_dim = int(X_tr_raw.shape[1]) if use_raw and X_tr_raw is not None else 0

    model = FineTuneTabJEPA(
        encoder=enc,
        out_dim=out_dim,
        hidden_dim=cfg.mlp_hidden,
        n_hidden=cfg.mlp_layers,
        dropout=cfg.mlp_dropout,
        raw_dim=raw_dim,
    ).to(device)

    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in model.parameters() if id(p) not in enc_ids]

    X_tr_j = torch.from_numpy(np.ascontiguousarray(X_tr_jepa, dtype=np.float32))
    X_va_j = torch.from_numpy(np.ascontiguousarray(X_va_jepa, dtype=np.float32))
    X_tr_r = (
        torch.from_numpy(np.ascontiguousarray(X_tr_raw, dtype=np.float32))
        if use_raw and X_tr_raw is not None
        else None
    )
    X_va_r = (
        torch.from_numpy(np.ascontiguousarray(X_va_raw, dtype=np.float32))
        if use_raw and X_va_raw is not None
        else None
    )

    eff_bs = (
        min(cfg.batch_size, max(16, len(X_tr_j) // 4))
        if len(X_tr_j) < cfg.batch_size * 2
        else cfg.batch_size
    )
    g = torch.Generator().manual_seed(seed)

    # -------- Stage 1: Linear/MLP Probe Warmup on Frozen Embeddings --------
    emb_tr_arr = (
        emb_tr_cached if emb_tr_cached is not None else extract_embeddings(model.encoder, X_tr_jepa, device)
    )
    emb_va_arr = (
        emb_va_cached if emb_va_cached is not None else extract_embeddings(model.encoder, X_va_jepa, device)
    )
    emb_tr_t = torch.from_numpy(np.ascontiguousarray(emb_tr_arr, dtype=np.float32))
    emb_va_t = torch.from_numpy(np.ascontiguousarray(emb_va_arr, dtype=np.float32))

    for p in enc_params:
        p.requires_grad = False

    lp_tensors: list[torch.Tensor] = [emb_tr_t]
    if use_raw and X_tr_r is not None:
        lp_tensors.append(X_tr_r)
    lp_tensors.append(y_tr_t)
    if w_tr_t is not None:
        lp_tensors.append(w_tr_t)

    lp_loader = DataLoader(
        TensorDataset(*lp_tensors),
        batch_size=eff_bs,
        shuffle=True,
        drop_last=len(emb_tr_t) > eff_bs,
        generator=g,
    )
    opt_lp = torch.optim.AdamW(head_params, lr=cfg.mlp_lr, weight_decay=cfg.mlp_weight_decay)
    sched_lp = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_lp, T_max=max(1, cfg.lp_epochs * len(lp_loader)), eta_min=0.0
    )

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0

    for _ in range(cfg.lp_epochs):
        model.train()
        model.encoder.eval()
        for bt in lp_loader:
            idx = 0
            zb = bt[idx].to(device, non_blocking=True)
            idx += 1
            if use_raw:
                xb_r: torch.Tensor | None = bt[idx].to(device, non_blocking=True)
                idx += 1
            else:
                xb_r = None
            yb = bt[idx].to(device, non_blocking=True)
            idx += 1
            wb = bt[idx].to(device, non_blocking=True) if w_tr_t is not None else None
            if len(zb) < 2:
                continue
            opt_lp.zero_grad(set_to_none=True)
            loss = _weighted_reduce(loss_fn(model.forward_from_embeddings(zb, xb_r), yb), wb)
            loss.backward()
            opt_lp.step()
            sched_lp.step()

        model.eval()
        vsum, wsum = 0.0, 0.0
        with torch.inference_mode():
            for st in range(0, len(emb_va_t), 2048):
                zb = emb_va_t[st : st + 2048].to(device)
                xb_r = X_va_r[st : st + 2048].to(device) if use_raw and X_va_r is not None else None
                yb = y_va_t[st : st + 2048].to(device)
                ps = loss_fn(model.forward_from_embeddings(zb, xb_r), yb)
                if w_va_t is not None:
                    wb = w_va_t[st : st + 2048].to(device)
                    vsum += float((ps * wb).sum().item())
                    wsum += float(wb.sum().item())
                else:
                    vsum += float(ps.sum().item())
                    wsum += float(len(zb))
        vl = vsum / max(1e-8, wsum)
        if vl < best_loss - 1e-6:
            best_loss = vl
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= cfg.lp_patience:
                break

    model.load_state_dict(best_state)

    # -------- Stage 2: Gentle Joint Fine-Tuning strictly in float32 --------
    for p in enc_params:
        p.requires_grad = True

    ft_tensors: list[torch.Tensor] = [X_tr_j]
    if use_raw and X_tr_r is not None:
        ft_tensors.append(X_tr_r)
    ft_tensors.append(y_tr_t)
    if w_tr_t is not None:
        ft_tensors.append(w_tr_t)

    ft_loader = DataLoader(
        TensorDataset(*ft_tensors),
        batch_size=eff_bs,
        shuffle=True,
        drop_last=len(X_tr_j) > eff_bs,
        generator=g,
    )
    opt_ft = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": cfg.ft_enc_lr, "weight_decay": cfg.mlp_weight_decay},
            {"params": head_params, "lr": cfg.ft_head_lr, "weight_decay": cfg.mlp_weight_decay},
        ]
    )
    total_steps = max(1, cfg.ft_epochs * len(ft_loader))
    warmup_steps = min(max(1, 2 * len(ft_loader)), total_steps // 5)

    def _lr_lam(cur: int) -> float:
        if cur < warmup_steps:
            return float(cur + 1) / float(max(1, warmup_steps))
        prog = float(cur - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched_ft = torch.optim.lr_scheduler.LambdaLR(opt_ft, _lr_lam)
    no_imp = 0

    for _ in range(cfg.ft_epochs):
        model.train()
        for bt in ft_loader:
            idx = 0
            xb_j = bt[idx].to(device, non_blocking=True)
            idx += 1
            if use_raw:
                xb_r = bt[idx].to(device, non_blocking=True)
                idx += 1
            else:
                xb_r = None
            yb = bt[idx].to(device, non_blocking=True)
            idx += 1
            wb = bt[idx].to(device, non_blocking=True) if w_tr_t is not None else None
            if len(xb_j) < 2:
                continue
            opt_ft.zero_grad(set_to_none=True)
            loss = _weighted_reduce(loss_fn(model(xb_j, xb_r), yb), wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_ft.step()
            sched_ft.step()

        model.eval()
        vsum, wsum = 0.0, 0.0
        with torch.inference_mode():
            for st in range(0, len(X_va_j), 1024):
                xb_j = X_va_j[st : st + 1024].to(device)
                xb_r = X_va_r[st : st + 1024].to(device) if use_raw and X_va_r is not None else None
                yb = y_va_t[st : st + 1024].to(device)
                ps = loss_fn(model(xb_j, xb_r), yb)
                if w_va_t is not None:
                    wb = w_va_t[st : st + 1024].to(device)
                    vsum += float((ps * wb).sum().item())
                    wsum += float(wb.sum().item())
                else:
                    vsum += float(ps.sum().item())
                    wsum += float(len(xb_j))
        vl = vsum / max(1e-8, wsum)
        if vl < best_loss - 1e-6:
            best_loss = vl
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= cfg.ft_patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, float(best_loss)


@dataclass
class HybridXGBReadout:
    """Unsupervised SVD(JEPA embeddings) + X_raw -> XGBoost hybrid readout (`JEPA-Boost`)."""

    xgb_model: Any
    svd_pool: TruncatedSVD
    svd_flat: TruncatedSVD
    pool_mean: np.ndarray
    flat_mean: np.ndarray
    task_type: str

    def transform_features(self, emb: np.ndarray, X_raw: np.ndarray) -> np.ndarray:
        p = emb.mean(axis=1) - self.pool_mean
        zp = self.svd_pool.transform(p).astype(np.float32)
        f = emb.reshape(len(emb), -1) - self.flat_mean
        zf = self.svd_flat.transform(f).astype(np.float32)
        return np.concatenate([X_raw, zp, zf], axis=1)

    def predict_proba(self, emb: np.ndarray, X_raw: np.ndarray) -> np.ndarray:
        X_aug = self.transform_features(emb, X_raw)
        return self.xgb_model.predict_proba(X_aug)

    def predict(self, emb: np.ndarray, X_raw: np.ndarray) -> np.ndarray:
        X_aug = self.transform_features(emb, X_raw)
        return self.xgb_model.predict(X_aug)


def fit_hybrid_xgb(
    emb_tr: np.ndarray,
    X_tr_raw: np.ndarray,
    y_tr: np.ndarray,
    emb_va: np.ndarray,
    X_va_raw: np.ndarray,
    y_va: np.ndarray,
    task_type: str,
    n_classes: int,
    seed: int,
    use_gpu: bool = False,
    sample_weight_tr: np.ndarray | None = None,
    sample_weight_va: np.ndarray | None = None,
) -> tuple[HybridXGBReadout, float]:
    """Fit leak-free unsupervised SVD(JEPA) + X_raw -> XGBoost and return `(readout, val_loss)`."""
    try:
        from xgboost import XGBClassifier, XGBRegressor
    except ImportError as exc:
        raise ImportError(
            "readout='hybrid_xgb' requires xgboost. Install with: pip install 'tabjepa[xgb]'"
        ) from exc

    n_tok = emb_tr.shape[1]
    k_auto = min(16, max(4, n_tok // 2))

    p_tr = emb_tr.mean(axis=1)
    p_mu = p_tr.mean(axis=0, keepdims=True).astype(np.float32)
    k_p = max(1, min(k_auto, p_tr.shape[1] - 1, len(p_tr) - 1))
    svd_p = TruncatedSVD(n_components=k_p, random_state=seed)
    zp_tr = svd_p.fit_transform(p_tr - p_mu).astype(np.float32)
    zp_va = svd_p.transform(emb_va.mean(axis=1) - p_mu).astype(np.float32)

    f_tr = emb_tr.reshape(len(emb_tr), -1)
    f_mu = f_tr.mean(axis=0, keepdims=True).astype(np.float32)
    k_f = max(1, min(k_auto, f_tr.shape[1] - 1, len(f_tr) - 1))
    svd_f = TruncatedSVD(n_components=k_f, random_state=seed + 1)
    zf_tr = svd_f.fit_transform(f_tr - f_mu).astype(np.float32)
    zf_va = svd_f.transform(emb_va.reshape(len(emb_va), -1) - f_mu).astype(np.float32)

    X_tr_aug = np.concatenate([X_tr_raw, zp_tr, zf_tr], axis=1)
    X_va_aug = np.concatenate([X_va_raw, zp_va, zf_va], axis=1)

    common: dict[str, Any] = dict(
        n_estimators=1000,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=seed,
        early_stopping_rounds=50,
    )
    if use_gpu and torch.cuda.is_available():
        common["device"] = "cuda"
    else:
        common["n_jobs"] = -1

    fit_kw: dict[str, Any] = {"verbose": False}
    if sample_weight_tr is not None:
        fit_kw["sample_weight"] = sample_weight_tr
    if sample_weight_va is not None:
        fit_kw["sample_weight_eval_set"] = [sample_weight_va]

    w_eval = sample_weight_va if sample_weight_va is not None else np.ones(len(y_va), dtype=np.float64)
    w_denom = float(np.sum(w_eval)) if float(np.sum(w_eval)) > 1e-8 else 1.0

    if task_type == "binary":
        m = XGBClassifier(eval_metric="logloss", **common)
        m.fit(X_tr_aug, y_tr.astype(np.int64), eval_set=[(X_va_aug, y_va.astype(np.int64))], **fit_kw)
        probs = np.clip(m.predict_proba(X_va_aug)[:, 1], 1e-7, 1.0 - 1e-7)
        per_s = -(y_va * np.log(probs) + (1.0 - y_va) * np.log(1.0 - probs))
        val_loss = float(np.sum(per_s * w_eval) / w_denom)
    elif task_type == "multiclass":
        m = XGBClassifier(
            objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss", **common
        )
        m.fit(X_tr_aug, y_tr.astype(np.int64), eval_set=[(X_va_aug, y_va.astype(np.int64))], **fit_kw)
        probs = np.clip(m.predict_proba(X_va_aug), 1e-7, 1.0)
        per_s = -np.log(probs[np.arange(len(y_va)), y_va.astype(np.int64)])
        val_loss = float(np.sum(per_s * w_eval) / w_denom)
    else:
        m = XGBRegressor(eval_metric="rmse", **common)
        m.fit(X_tr_aug, y_tr.astype(np.float32), eval_set=[(X_va_aug, y_va.astype(np.float32))], **fit_kw)
        preds = m.predict(X_va_aug)
        per_s = (preds - y_va) ** 2
        val_loss = float(np.sum(per_s * w_eval) / w_denom)

    ro = HybridXGBReadout(
        xgb_model=m,
        svd_pool=svd_p,
        svd_flat=svd_f,
        pool_mean=p_mu,
        flat_mean=f_mu,
        task_type=task_type,
    )
    return ro, val_loss
