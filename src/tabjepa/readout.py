"""Downstream supervised readouts (TabM + HL-Gauss, Frozen MLP, fp32 LP-FT, Hybrid JEPA-Boost)."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from torch.utils.data import DataLoader, TensorDataset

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
    gather_tokens,
)
from tabjepa.config import ResolvedConfig
from tabjepa.objectives import compute_correlation_blocks, sample_feature_masks_gpu
from tabjepa.pretrain import extract_embeddings, set_all_seeds
from tabjepa.sadl import SADLRegularizer, SIGRegRegularizer, no_dropout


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


# =============================================================================
# TabM Parameter-Efficient Ensembling (+ HL-Gauss Distributional Regression)
# =============================================================================


@dataclass
class TabMReadoutBundle:
    """Wrapper bundling a trained TabM head (frozen or fine-tuned) with optional HL-Gauss codec."""

    model: TabMHead | FineTuneTabM | MissingAwareTabM
    hl_gauss: HLGaussCodec | None
    task_type: str
    n_classes: int
    is_frozen: bool
    uses_ple_skip: bool


def _tabm_member_loss(
    preds_k: torch.Tensor,
    y: torch.Tensor,
    task_type: str,
    hl_gauss: HLGaussCodec | None = None,
) -> torch.Tensor:
    """Mean of per-member losses `[B]` (TabM ICLR 2025: prevents ensemble collapse)."""
    if task_type == "regression":
        if hl_gauss is not None:
            return hl_gauss.loss_from_logits(preds_k, y).mean(dim=1)
        return (preds_k - y.unsqueeze(1)).square().mean(dim=1)
    if task_type == "binary":
        return F.binary_cross_entropy_with_logits(
            preds_k, y.unsqueeze(1).expand_as(preds_k), reduction="none"
        ).mean(dim=1)
    B, k, C = preds_k.shape
    y_rep = y.unsqueeze(1).expand(B, k).reshape(-1)
    return F.cross_entropy(preds_k.reshape(B * k, C), y_rep, reduction="none").view(B, k).mean(dim=1)


def _tabm_aggregate_outputs(
    preds_k: torch.Tensor,
    task_type: str,
    hl_gauss: HLGaussCodec | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Aggregate `[B, k, ...]` into `(point_or_probs, epistemic_or_total_std, hl_probs_or_None)`."""
    if task_type == "regression":
        if hl_gauss is not None:
            probs_k = F.softmax(preds_k, dim=-1)  # [B, k, M]
            probs_mix = probs_k.mean(dim=1)  # [B, M]
            mean, total_std = hl_gauss.probs_to_mean_std(probs_mix)
            return mean, total_std, probs_mix
        sd = preds_k.std(dim=1) if preds_k.size(1) > 1 else torch.zeros_like(preds_k[:, 0])
        return preds_k.mean(dim=1), sd, None
    if task_type == "binary":
        probs_k = torch.sigmoid(preds_k)  # [B, k]
        p1 = probs_k.mean(dim=1)
        sd = probs_k.std(dim=1) if probs_k.size(1) > 1 else torch.zeros_like(p1)
        return torch.stack([1.0 - p1, p1], dim=-1), sd, None
    probs_k = F.softmax(preds_k, dim=-1)  # [B, k, C]
    probs = probs_k.mean(dim=1)
    sd = (
        probs_k.std(dim=1).mean(dim=-1)
        if probs_k.size(1) > 1
        else torch.zeros(probs.size(0), device=probs.device, dtype=probs.dtype)
    )
    return probs, sd, None


def _tabm_eval_sample_loss(
    agg: torch.Tensor, y: torch.Tensor, task_type: str
) -> torch.Tensor:
    """Per-sample ensemble validation loss `[B]` (exact MSE for reg, NLL for cls)."""
    if task_type == "regression":
        return (agg - y).square()
    if task_type == "binary":
        p1 = agg[:, 1].clamp(1e-7, 1.0 - 1e-7)
        return -(y * p1.log() + (1.0 - y) * (1.0 - p1).log())
    p = agg.clamp(1e-7, 1.0)
    return -p[torch.arange(len(y), device=y.device), y].log()


def fit_frozen_tabm(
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
) -> tuple[TabMReadoutBundle, float]:
    """Train a TabM BatchEnsemble head (+ optional HL-Gauss) on frozen EMA embeddings."""
    set_all_seeds(seed)
    use_hlg = task_type == "regression" and cfg.regression_loss == "hl_gauss"
    hl_gauss: HLGaussCodec | None = None
    if use_hlg:
        hl_gauss = HLGaussCodec(
            float(np.min(y_tr)),
            float(np.max(y_tr)),
            n_bins=cfg.hl_gauss_bins,
            sigma_ratio=cfg.hl_gauss_sigma_ratio,
        ).to(device)
        out_dim = hl_gauss.n_bins
    elif task_type == "multiclass":
        out_dim = int(n_classes)
    else:
        out_dim = 1

    y_dtype = torch.int64 if task_type == "multiclass" else torch.float32
    y_tr_t = torch.from_numpy(np.ascontiguousarray(y_tr)).to(y_dtype)
    y_va_t = torch.from_numpy(np.ascontiguousarray(y_va)).to(y_dtype)
    w_tr_t, w_va_t = _prep_weights(sample_weight_tr, sample_weight_va, len(y_tr_t), len(y_va_t))
    X_tr_t = torch.from_numpy(np.ascontiguousarray(emb_tr, dtype=np.float32))
    X_va_t = torch.from_numpy(np.ascontiguousarray(emb_va, dtype=np.float32))

    model = TabMHead(
        input_shape=tuple(emb_tr.shape[1:]),
        out_dim=out_dim,
        k=cfg.tabm_k,
        hidden_dim=cfg.mlp_hidden,
        n_hidden=cfg.tabm_layers,
        dropout=cfg.mlp_dropout,
    ).to(device)

    eff_bs = min(cfg.batch_size, 256)
    if len(X_tr_t) < eff_bs * 2:
        eff_bs = min(eff_bs, max(16, len(X_tr_t) // 4))
    g = torch.Generator().manual_seed(seed)
    ds = TensorDataset(X_tr_t, y_tr_t, w_tr_t) if w_tr_t is not None else TensorDataset(X_tr_t, y_tr_t)
    loader = DataLoader(ds, batch_size=eff_bs, shuffle=True, drop_last=len(X_tr_t) > eff_bs, generator=g)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.tabm_lr, weight_decay=cfg.tabm_weight_decay)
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
            ps = _tabm_member_loss(model(xb), yb, task_type, hl_gauss=hl_gauss)
            loss = _weighted_reduce(ps, wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        model.eval()
        vsum, wsum = 0.0, 0.0
        with torch.inference_mode():
            for st in range(0, len(X_va_t), 1024):
                xb = X_va_t[st : st + 1024].to(device)
                yb = y_va_t[st : st + 1024].to(device)
                agg, _, _ = _tabm_aggregate_outputs(model(xb), task_type, hl_gauss=hl_gauss)
                ps = _tabm_eval_sample_loss(agg, yb, task_type)
                if w_va_t is not None:
                    wb = w_va_t[st : st + 1024].to(device)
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
    bundle = TabMReadoutBundle(
        model=model,
        hl_gauss=hl_gauss,
        task_type=task_type,
        n_classes=int(n_classes),
        is_frozen=True,
        uses_ple_skip=False,
    )
    return bundle, float(best_loss)


def fit_lp_ft_tabm(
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
    X_tr_skip: np.ndarray | None = None,
    X_va_skip: np.ndarray | None = None,
    emb_tr_cached: np.ndarray | None = None,
    emb_va_cached: np.ndarray | None = None,
    sample_weight_tr: np.ndarray | None = None,
    sample_weight_va: np.ndarray | None = None,
) -> tuple[TabMReadoutBundle, float]:
    """Two-stage fp32 LP-FT with TabM BatchEnsemble head (+ optional PLE-Skip & HL-Gauss)."""
    set_all_seeds(seed)
    enc = copy.deepcopy(encoder_init).to(device)
    use_hlg = task_type == "regression" and cfg.regression_loss == "hl_gauss"
    hl_gauss: HLGaussCodec | None = None
    if use_hlg:
        hl_gauss = HLGaussCodec(
            float(np.min(y_tr)),
            float(np.max(y_tr)),
            n_bins=cfg.hl_gauss_bins,
            sigma_ratio=cfg.hl_gauss_sigma_ratio,
        ).to(device)
        out_dim = hl_gauss.n_bins
    elif task_type == "multiclass":
        out_dim = int(n_classes)
    else:
        out_dim = 1

    y_dtype = torch.int64 if task_type == "multiclass" else torch.float32
    y_tr_t = torch.from_numpy(np.ascontiguousarray(y_tr)).to(y_dtype)
    y_va_t = torch.from_numpy(np.ascontiguousarray(y_va)).to(y_dtype)
    w_tr_t, w_va_t = _prep_weights(sample_weight_tr, sample_weight_va, len(y_tr_t), len(y_va_t))

    use_skip = X_tr_skip is not None and X_va_skip is not None
    skip_dim = int(X_tr_skip.shape[1]) if use_skip and X_tr_skip is not None else 0

    model = FineTuneTabM(
        encoder=enc,
        out_dim=out_dim,
        k=cfg.tabm_k,
        hidden_dim=cfg.mlp_hidden,
        n_hidden=cfg.tabm_layers,
        dropout=cfg.mlp_dropout,
        skip_dim=skip_dim,
    ).to(device)

    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in model.parameters() if id(p) not in enc_ids]

    X_tr_j = torch.from_numpy(np.ascontiguousarray(X_tr_jepa, dtype=np.float32))
    X_va_j = torch.from_numpy(np.ascontiguousarray(X_va_jepa, dtype=np.float32))
    X_tr_s = (
        torch.from_numpy(np.ascontiguousarray(X_tr_skip, dtype=np.float32))
        if use_skip and X_tr_skip is not None
        else None
    )
    X_va_s = (
        torch.from_numpy(np.ascontiguousarray(X_va_skip, dtype=np.float32))
        if use_skip and X_va_skip is not None
        else None
    )

    eff_bs = min(cfg.batch_size, 256)
    if len(X_tr_j) < eff_bs * 2:
        eff_bs = min(eff_bs, max(16, len(X_tr_j) // 4))
    g = torch.Generator().manual_seed(seed)

    # -------- Stage 1: Frozen Embeddings Warmup --------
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
    if use_skip and X_tr_s is not None:
        lp_tensors.append(X_tr_s)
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
    opt_lp = torch.optim.AdamW(head_params, lr=cfg.tabm_lr, weight_decay=cfg.tabm_weight_decay)
    sched_lp = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_lp, T_max=max(1, cfg.lp_epochs * len(lp_loader)), eta_min=0.0
    )

    def _eval_val(use_enc: bool) -> float:
        model.eval()
        vsum, wsum = 0.0, 0.0
        with torch.inference_mode():
            for st in range(0, len(y_va_t), 1024):
                yb = y_va_t[st : st + 1024].to(device)
                xs = X_va_s[st : st + 1024].to(device) if (use_skip and X_va_s is not None) else None
                if use_enc:
                    pk = model(X_va_j[st : st + 1024].to(device), xs)
                else:
                    pk = model.forward_from_embeddings(emb_va_t[st : st + 1024].to(device), xs)
                agg, _, _ = _tabm_aggregate_outputs(pk, task_type, hl_gauss=hl_gauss)
                ps = _tabm_eval_sample_loss(agg, yb, task_type)
                if w_va_t is not None:
                    wb = w_va_t[st : st + 1024].to(device)
                    vsum += float((ps * wb).sum().item())
                    wsum += float(wb.sum().item())
                else:
                    vsum += float(ps.sum().item())
                    wsum += float(len(yb))
        return vsum / max(1e-8, wsum)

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
            if use_skip:
                xs: torch.Tensor | None = bt[idx].to(device, non_blocking=True)
                idx += 1
            else:
                xs = None
            yb = bt[idx].to(device, non_blocking=True)
            idx += 1
            wb = bt[idx].to(device, non_blocking=True) if w_tr_t is not None else None
            if len(zb) < 2:
                continue
            opt_lp.zero_grad(set_to_none=True)
            ps = _tabm_member_loss(
                model.forward_from_embeddings(zb, xs), yb, task_type, hl_gauss=hl_gauss
            )
            loss = _weighted_reduce(ps, wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_params, 1.0)
            opt_lp.step()
            sched_lp.step()

        vl = _eval_val(use_enc=False)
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
    if use_skip and X_tr_s is not None:
        ft_tensors.append(X_tr_s)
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
            {"params": head_params, "lr": cfg.ft_head_lr, "weight_decay": cfg.tabm_weight_decay},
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
            if use_skip:
                xs = bt[idx].to(device, non_blocking=True)
                idx += 1
            else:
                xs = None
            yb = bt[idx].to(device, non_blocking=True)
            idx += 1
            wb = bt[idx].to(device, non_blocking=True) if w_tr_t is not None else None
            if len(xb_j) < 2:
                continue
            opt_ft.zero_grad(set_to_none=True)
            ps = _tabm_member_loss(model(xb_j, xs), yb, task_type, hl_gauss=hl_gauss)
            loss = _weighted_reduce(ps, wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_ft.step()
            sched_ft.step()

        vl = _eval_val(use_enc=True)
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
    bundle = TabMReadoutBundle(
        model=model,
        hl_gauss=hl_gauss,
        task_type=task_type,
        n_classes=int(n_classes),
        is_frozen=False,
        uses_ple_skip=use_skip,
    )
    return bundle, float(best_loss)


def fit_masked_tabm(
    encoder_init: TabularJEPAEncoder,
    train: tuple[np.ndarray, np.ndarray, np.ndarray],
    y_tr: np.ndarray,
    val: tuple[np.ndarray, np.ndarray, np.ndarray],
    y_va: np.ndarray,
    task_type: str,
    n_classes: int,
    cfg: ResolvedConfig,
    seed: int,
    device: torch.device,
    skip_slices: list[tuple[int, int]],
    raw_to_tok: dict[int, int],
    gentle: bool = False,
    sample_weight_tr: np.ndarray | None = None,
    sample_weight_va: np.ndarray | None = None,
) -> tuple[TabMReadoutBundle, float]:
    """End-to-end supervised training that randomly hides columns, with weight averaging (EMA).

    `train` / `val` are `(X_model, X_ple, missing_mask)`. Early stopping uses the returned loss: the mean
    of the clean validation loss and the loss on a fixed randomly masked copy. `gentle` keeps the encoder
    close to its pretrained weights and reads encoder tokens only (no PLE skip).
    """
    set_all_seeds(seed)
    hl_gauss: HLGaussCodec | None = None
    if task_type == "regression" and cfg.regression_loss == "hl_gauss":
        hl_gauss = HLGaussCodec(
            float(np.min(y_tr)), float(np.max(y_tr)), n_bins=cfg.hl_gauss_bins, sigma_ratio=cfg.hl_gauss_sigma_ratio
        ).to(device)
    out_dim = hl_gauss.n_bins if hl_gauss is not None else (int(n_classes) if task_type == "multiclass" else 1)
    model = MissingAwareTabM(
        copy.deepcopy(encoder_init), out_dim, skip_slices, raw_to_tok,
        k=cfg.tabm_k, hidden_dim=cfg.mlp_hidden, n_hidden=cfg.tabm_layers, dropout=cfg.mlp_dropout,
        use_skip=not gentle,
    ).to(device)
    for p in model.parameters():
        p.requires_grad_(True)
    ema = copy.deepcopy(model).eval()

    y_dtype = torch.int64 if task_type == "multiclass" else torch.float32
    w_tr, w_va = _prep_weights(sample_weight_tr, sample_weight_va, len(y_tr), len(y_va))
    tr = [torch.from_numpy(np.ascontiguousarray(a)) for a in train] + [torch.from_numpy(np.asarray(y_tr)).to(y_dtype)]
    if w_tr is not None:
        tr.append(w_tr)
    # Index batches on the GPU when the table fits; otherwise stream them from host memory.
    if sum(t.numel() * t.element_size() for t in tr) <= 4 * cfg.vram_stream_threshold_mb * 1024**2:
        tr = [t.to(device) for t in tr]
    store = tr[0].device

    va_mask = val[2] | (np.random.default_rng(seed + 8).random(val[2].shape) < cfg.masked_val_rate)
    va = [torch.from_numpy(np.ascontiguousarray(a)) for a in (val[0], val[1], val[2], va_mask)]
    y_va_t = torch.from_numpy(np.asarray(y_va)).to(y_dtype)

    @torch.inference_mode()
    def _val_loss(mask: torch.Tensor) -> float:
        tot, wsum = 0.0, 0.0
        for st in range(0, len(y_va_t), 1024):
            sl = slice(st, st + 1024)
            agg, _, _ = _tabm_aggregate_outputs(
                ema(va[0][sl].to(device), va[1][sl].to(device), mask[sl].to(device)), task_type, hl_gauss=hl_gauss
            )
            ps = _tabm_eval_sample_loss(agg, y_va_t[sl].to(device), task_type)
            w = w_va[sl].to(device) if w_va is not None else torch.ones_like(ps)
            tot, wsum = tot + float((ps * w).sum()), wsum + float(w.sum())
        return tot / max(1e-8, wsum)

    n, n_cols = len(y_tr), len(skip_slices)
    bs = min(256 if n < 50_000 or gentle else 512, max(16, n // 16))
    ipe = max(1, n // bs)
    epochs = max(cfg.masked_epochs, math.ceil(cfg.masked_min_steps / ipe))
    patience = math.ceil(cfg.masked_patience * epochs / max(1, cfg.masked_epochs))
    enc_params = list(model.net.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": cfg.masked_gentle_enc_lr if gentle else cfg.masked_enc_lr, "weight_decay": cfg.mlp_weight_decay},
            {
                "params": [p for p in model.parameters() if id(p) not in enc_ids],
                "lr": cfg.masked_gentle_head_lr if gentle else cfg.masked_head_lr,
                "weight_decay": cfg.tabm_weight_decay,
            },
        ]
    )
    total = max(1, epochs * ipe)
    warm = max(1, min(2 * ipe, total // 5))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))),
    )
    g_idx = torch.Generator(device=store).manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed + 1)

    best, best_state, bad, step = float("inf"), copy.deepcopy(ema.state_dict()), 0, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=store, generator=g_idx)
        for b in range(ipe):
            idx = perm[b * bs : (b + 1) * bs]
            xb, xs, miss, yb, *wb = (t[idx].to(device, non_blocking=True) for t in tr)
            rate = cfg.masked_max_rate * torch.rand(len(idx), 1, device=device, generator=g)
            hit = torch.rand(len(idx), 1, device=device, generator=g) < cfg.masked_prob
            miss = miss | (hit & (torch.rand(len(idx), n_cols, device=device, generator=g) < rate))
            ps = _tabm_member_loss(model(xb, xs, miss), yb, task_type, hl_gauss=hl_gauss)
            opt.zero_grad(set_to_none=True)
            _weighted_reduce(ps, wb[0] if wb else None).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            decay = min(cfg.masked_ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1.0 - decay)
        mixed = 0.5 * (_val_loss(va[2]) + _val_loss(va[3]))
        if mixed < best - 1e-6:
            best, best_state, bad = mixed, copy.deepcopy(ema.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break

    ema.load_state_dict(best_state)
    bundle = TabMReadoutBundle(
        model=ema.eval(), hl_gauss=hl_gauss, task_type=task_type, n_classes=int(n_classes),
        is_frozen=False, uses_ple_skip=True,  # the model ignores the PLE view when `use_skip=False`
    )
    return bundle, float(best)


def fit_joint_jepa_tabm(
    ctx_enc_init: TabularJEPAEncoder,
    tgt_enc_init: TabularJEPAEncoder,
    predictor_init: TabularJEPAPredictor,
    train: tuple[np.ndarray, np.ndarray, np.ndarray],
    y_tr: np.ndarray,
    val: tuple[np.ndarray, np.ndarray, np.ndarray],
    y_va: np.ndarray,
    task_type: str,
    n_classes: int,
    cfg: ResolvedConfig,
    seed: int,
    device: torch.device,
    skip_slices: list[tuple[int, int]],
    raw_to_tok: dict[int, int],
    *,
    num_indices: list[int],
    cardinalities: list[tuple[int, int]],
    use_skip: bool = False,
    X_unlabeled_model: np.ndarray | None = None,
    sample_weight_tr: np.ndarray | None = None,
    sample_weight_va: np.ndarray | None = None,
) -> tuple[TabMReadoutBundle, float, TabularJEPAPredictor]:
    """True Joint Semi-Supervised JEPA + TabM Co-Training (`v0.4.0`).

    Keeps the real `TabularJEPAPredictor` Transformer, EMA target encoder (`ema.net.encoder`),
    and `SIGReg`/`SADL` (inside `no_dropout`) live during supervised training:
      - Supervised branch trains `MissingAwareTabM` on labeled rows (with random column masking),
        anchoring y-predictive directions so JEPA cannot discard them (`arXiv:2612.26987`).
      - Asymmetric JEPA branch runs visible-only context encoding + Transformer predictor
        on labeled + optional `X_unlabeled_model` rows, preventing fine-tuning forgetting and
        keeping the predictor synchronized with the task-adapted encoder for OOD & TTA.
    """
    set_all_seeds(seed)
    hl_gauss: HLGaussCodec | None = None
    if task_type == "regression" and cfg.regression_loss == "hl_gauss":
        hl_gauss = HLGaussCodec(
            float(np.min(y_tr)),
            float(np.max(y_tr)),
            n_bins=cfg.hl_gauss_bins,
            sigma_ratio=cfg.hl_gauss_sigma_ratio,
        ).to(device)
    out_dim = (
        hl_gauss.n_bins
        if hl_gauss is not None
        else (int(n_classes) if task_type == "multiclass" else 1)
    )

    model = MissingAwareTabM(
        copy.deepcopy(ctx_enc_init),
        out_dim,
        skip_slices,
        raw_to_tok,
        k=cfg.tabm_k,
        hidden_dim=cfg.mlp_hidden,
        n_hidden=cfg.tabm_layers,
        dropout=cfg.mlp_dropout,
        use_skip=use_skip,
    ).to(device)
    for p in model.parameters():
        p.requires_grad_(True)

    ema = copy.deepcopy(model).eval()
    ema.net.encoder.load_state_dict(tgt_enc_init.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)

    predictor = copy.deepcopy(predictor_init).to(device)
    for p in predictor.parameters():
        p.requires_grad_(True)

    sadl_reg: SADLRegularizer | None = None
    sigreg_reg: SIGRegRegularizer | None = None
    if cfg.jepa_cotrain_reg_weight > 0.0:
        if cfg.anti_collapse in ("sadl", "visreg"):
            sadl_reg = SADLRegularizer(
                demand_weight=cfg.sadl_demand_weight,
                supply_weight=cfg.sadl_supply_weight if cfg.anti_collapse != "visreg" else 0.0,
                num_proj=cfg.sadl_num_proj,
                visreg_eps=cfg.sadl_visreg_eps,
            ).to(device)
        elif cfg.anti_collapse in ("sigreg", "sadl_sigreg"):
            sigreg_reg = SIGRegRegularizer(
                num_proj=cfg.sigreg_num_proj,
                weight=cfg.sigreg_weight,
            ).to(device)

    y_dtype = torch.int64 if task_type == "multiclass" else torch.float32
    w_tr, w_va = _prep_weights(sample_weight_tr, sample_weight_va, len(y_tr), len(y_va))
    tr = [torch.from_numpy(np.ascontiguousarray(a)) for a in train] + [
        torch.from_numpy(np.asarray(y_tr)).to(y_dtype)
    ]
    if w_tr is not None:
        tr.append(w_tr)
    if sum(t.numel() * t.element_size() for t in tr) <= 4 * cfg.vram_stream_threshold_mb * 1024**2:
        tr = [t.to(device) for t in tr]
    store = tr[0].device

    if X_unlabeled_model is not None and len(X_unlabeled_model) > 0:
        x_pool_np = np.ascontiguousarray(
            np.concatenate([train[0], X_unlabeled_model], axis=0), dtype=np.float32
        )
    else:
        x_pool_np = np.ascontiguousarray(train[0], dtype=np.float32)
    pool_on_gpu = x_pool_np.nbytes <= int(2 * cfg.vram_stream_threshold_mb * 1024**2)
    x_pool = (
        torch.from_numpy(x_pool_np).to(device)
        if pool_on_gpu
        else torch.from_numpy(x_pool_np).pin_memory()
    )
    pool_n = len(x_pool)

    D = len(num_indices) + len(cardinalities)
    block_ids_t: torch.Tensor | None = None
    if cfg.mask_strategy == "corr_block":
        blk_np = compute_correlation_blocks(
            x_pool_np,
            num_indices=num_indices,
            cardinalities=cardinalities,
            target_block_size=cfg.corr_block_size,
            seed=seed,
        )
        block_ids_t = torch.from_numpy(blk_np).long().to(device)

    min_ctx = max(1, round(D * cfg.mask_min_ctx_share))
    max_ctx = max(min_ctx, round(D * cfg.mask_max_ctx_share))
    min_trgt = max(1, round(D * cfg.mask_min_trgt_share))
    max_trgt = max(min_trgt, round(D * cfg.mask_max_trgt_share))

    va_mask = val[2] | (
        np.random.default_rng(seed + 8).random(val[2].shape) < cfg.masked_val_rate
    )
    va = [torch.from_numpy(np.ascontiguousarray(a)) for a in (val[0], val[1], val[2], va_mask)]
    y_va_t = torch.from_numpy(np.asarray(y_va)).to(y_dtype)

    @torch.inference_mode()
    def _val_loss(mask: torch.Tensor) -> float:
        tot, wsum = 0.0, 0.0
        for st in range(0, len(y_va_t), 1024):
            sl = slice(st, st + 1024)
            agg, _, _ = _tabm_aggregate_outputs(
                ema(va[0][sl].to(device), va[1][sl].to(device), mask[sl].to(device)),
                task_type,
                hl_gauss=hl_gauss,
            )
            ps = _tabm_eval_sample_loss(agg, y_va_t[sl].to(device), task_type)
            w = w_va[sl].to(device) if w_va is not None else torch.ones_like(ps)
            tot, wsum = tot + float((ps * w).sum()), wsum + float(w.sum())
        return tot / max(1e-8, wsum)

    n, n_cols = len(y_tr), len(skip_slices)
    bs = min(256 if (n < 50_000 or not use_skip) else 512, max(16, n // 16))
    jepa_bs = min(128, max(16, pool_n // 2))
    ipe = max(1, n // bs)
    epochs = max(cfg.masked_epochs, math.ceil(cfg.masked_min_steps / ipe))
    patience = math.ceil(cfg.masked_patience * epochs / max(1, cfg.masked_epochs))

    enc_params = list(model.net.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in model.parameters() if id(p) not in enc_ids]
    pred_params = list(predictor.parameters())

    enc_lr = cfg.jepa_cotrain_enc_lr if not use_skip else cfg.masked_enc_lr
    head_lr = cfg.jepa_cotrain_head_lr if not use_skip else cfg.masked_head_lr
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": enc_lr, "weight_decay": cfg.mlp_weight_decay},
            {"params": head_params, "lr": head_lr, "weight_decay": cfg.tabm_weight_decay},
            {"params": pred_params, "lr": cfg.jepa_cotrain_pred_lr, "weight_decay": 0.0},
        ]
    )
    total = max(1, epochs * ipe)
    warm = max(1, min(2 * ipe, total // 5))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm
        if s < warm
        else 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))),
    )

    g_idx = torch.Generator(device=store).manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed + 1)
    g_pool = torch.Generator(device=x_pool.device).manual_seed(seed + 77)
    g_mask = torch.Generator(device=device).manual_seed(seed + 10_000)

    amp_enabled = cfg.use_amp_bf16 and device.type == "cuda"
    best = float("inf")
    best_state = copy.deepcopy(ema.state_dict())
    best_pred_state = copy.deepcopy(predictor.state_dict())
    bad, step = 0, 0
    all_params = list(model.parameters()) + pred_params

    for _ in range(epochs):
        model.train()
        predictor.train()
        perm = torch.randperm(n, device=store, generator=g_idx)
        for b in range(ipe):
            idx = perm[b * bs : (b + 1) * bs]
            xb, xs, miss, yb, *wb = (t[idx].to(device, non_blocking=True) for t in tr)
            rate = cfg.masked_max_rate * torch.rand(len(idx), 1, device=device, generator=g)
            hit = torch.rand(len(idx), 1, device=device, generator=g) < cfg.masked_prob
            u = torch.rand(len(idx), n_cols, device=device, generator=g)
            miss_aug = miss | (hit & (u < rate))

            out = model(xb, xs, miss_aug)
            ps = _tabm_member_loss(out, yb, task_type, hl_gauss=hl_gauss)
            sup_loss = _weighted_reduce(ps, wb[0] if wb else None)

            jepa_total = torch.zeros((), device=device, dtype=torch.float32)
            if cfg.jepa_cotrain_weight > 0.0 and D >= 2:
                p_idx = torch.randint(0, pool_n, (jepa_bs,), device=x_pool.device, generator=g_pool)
                xj = x_pool[p_idx].to(device, non_blocking=True)
                masks_enc, masks_pred = sample_feature_masks_gpu(
                    batch_size=len(xj),
                    n_features=D,
                    min_ctx=min_ctx,
                    max_ctx=max_ctx,
                    min_trgt=min_trgt,
                    max_trgt=max_trgt,
                    num_preds=cfg.jepa_cotrain_num_preds,
                    device=device,
                    rng=g_mask,
                    n_reg_tokens=cfg.n_reg_tokens,
                    block_ids=block_ids_t,
                    block_prob=cfg.corr_block_prob,
                )
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
                ):
                    with torch.no_grad():
                        h_tgt_full = ema.net.encoder(xj)
                    z_ctx = model.net.encoder(xj, masks=masks_enc)
                    h_tgt_norm = F.layer_norm(h_tgt_full.float(), (cfg.d_model,))
                    h_tgt_hid = gather_tokens(h_tgt_norm, masks_pred)
                    if isinstance(predictor, VarTJEPAPredictor):
                        mu_hid, logvar_hid, _ = predictor.forward_variational(
                            z_ctx, masks_enc, masks_pred
                        )
                        sq_err = (mu_hid.float() - h_tgt_hid).square()
                        var_p = logvar_hid.float().exp()
                        nll = 0.5 * (sq_err / var_p + logvar_hid.float())
                        pred_loss = (
                            (nll * var_p.detach().pow(0.5)).mean()
                            + 0.01 * logvar_hid.float().square().mean()
                        )
                    else:
                        z_pred_hid = predictor(z_ctx, masks_enc, masks_pred)
                        pred_loss = (z_pred_hid.float() - h_tgt_hid).abs().mean()

                reg_loss = torch.zeros((), device=device, dtype=torch.float32)
                if sadl_reg is not None or sigreg_reg is not None:
                    xj_reg = xj[: min(64, len(xj))]
                    with no_dropout(model.net.encoder):
                        z_f, h_f = model.net.encoder(xj_reg, masks=None, return_h=True)
                    if sadl_reg is not None:
                        reg_loss = reg_loss + sadl_reg(
                            h_f, z_f, demand_only=(cfg.anti_collapse == "visreg")
                        )["loss"]
                    if sigreg_reg is not None:
                        reg_loss = reg_loss + sigreg_reg(z_f)

                jepa_total = pred_loss + cfg.jepa_cotrain_reg_weight * reg_loss

            total_loss = sup_loss + cfg.jepa_cotrain_weight * jepa_total
            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            sched.step()
            step += 1

            decay = min(cfg.masked_ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()), list(model.parameters()), 1.0 - decay
                )

        mixed = 0.5 * (_val_loss(va[2]) + _val_loss(va[3]))
        if mixed < best - 1e-6:
            best = mixed
            best_state = copy.deepcopy(ema.state_dict())
            best_pred_state = copy.deepcopy(predictor.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    ema.load_state_dict(best_state)
    predictor.load_state_dict(best_pred_state)
    bundle = TabMReadoutBundle(
        model=ema.eval(),
        hl_gauss=hl_gauss,
        task_type=task_type,
        n_classes=int(n_classes),
        is_frozen=False,
        uses_ple_skip=True,  # model ignores PLE view when use_skip=False
    )
    return bundle, float(best), predictor.eval()


@torch.inference_mode()
def predict_tabm_bundle(
    bundle: TabMReadoutBundle,
    X_in: np.ndarray,
    device: torch.device,
    X_skip: np.ndarray | None = None,
    from_embeddings: bool = False,
    miss_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Run batched TabM inference returning `(preds_or_probs, std, hl_gauss_probs_or_None)`."""
    bundle.model.eval().to(device)
    if bundle.hl_gauss is not None:
        bundle.hl_gauss.to(device)
    outs, stds, hps = [], [], []
    n = len(X_in)
    for st in range(0, n, 1024):
        xb = torch.from_numpy(np.ascontiguousarray(X_in[st : st + 1024], dtype=np.float32)).to(device)
        xs = (
            torch.from_numpy(np.ascontiguousarray(X_skip[st : st + 1024], dtype=np.float32)).to(device)
            if (X_skip is not None and bundle.uses_ple_skip)
            else None
        )
        if isinstance(bundle.model, MissingAwareTabM):
            assert xs is not None and miss_mask is not None
            pk = bundle.model(xb, xs, torch.from_numpy(miss_mask[st : st + 1024]).to(device))
        elif isinstance(bundle.model, FineTuneTabM):
            pk = bundle.model.forward_from_embeddings(xb, xs) if from_embeddings else bundle.model(xb, xs)
        else:
            pk = bundle.model(xb)
        agg, sd, hp = _tabm_aggregate_outputs(pk, bundle.task_type, hl_gauss=bundle.hl_gauss)
        outs.append(agg.float().cpu().numpy())
        stds.append(sd.float().cpu().numpy())
        if hp is not None:
            hps.append(hp.float().cpu().numpy())
    hp_arr = np.concatenate(hps, axis=0) if hps else None
    return np.concatenate(outs, axis=0), np.concatenate(stds, axis=0), hp_arr


# =============================================================================
# Classic v0.1 Readouts (Frozen MLP, LP-FT, LP-FT+RawSkip, Hybrid JEPA-Boost)
# =============================================================================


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


# =============================================================================
# Missing-aware blend: masked TabM + XGBoost trained on complete and masked rows
# =============================================================================


def require_xgboost(readout: str) -> None:
    """Fail before any training starts when `readout` needs XGBoost and it is not installed."""
    try:
        import xgboost  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            f"readout={readout!r} requires xgboost. Install with: pip install 'tabjepa[xgb]'"
        ) from exc


def _hide_raw(X_raw: np.ndarray, miss: np.ndarray, ohe_slices: list[tuple[int, int]]) -> np.ndarray:
    """Copy of the tree features with every missing column (all its one-hot slots) set to NaN."""
    out = X_raw.copy()
    for c, (s, e) in enumerate(ohe_slices):
        out[miss[:, c], s:e] = np.nan
    return out


@dataclass
class MaskedBlendReadout:
    """`weight * net + (1 - weight) * xgb`; both models accept any subset of missing columns."""

    net: TabMReadoutBundle
    net_name: str  # "masked_tabm" | "masked_tabm_gentle"
    xgb_model: Any
    weight: float  # share of the network, chosen on validation
    ohe_slices: list[tuple[int, int]]

    def predict_xgb(self, X_raw: np.ndarray, miss: np.ndarray) -> np.ndarray:
        X = _hide_raw(X_raw, miss, self.ohe_slices)
        m = self.xgb_model
        return m.predict(X) if self.net.task_type == "regression" else m.predict_proba(X)

    def predict(
        self, X_model: np.ndarray, X_raw: np.ndarray, X_ple: np.ndarray, miss: np.ndarray, device: torch.device
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Return `(blended_preds_or_probs, net_std, net_hl_gauss_probs_or_None)`."""
        agg, sd, hp = predict_tabm_bundle(self.net, X_model, device, X_skip=X_ple, miss_mask=miss)
        if self.weight < 1.0:
            agg = self.weight * agg + (1.0 - self.weight) * self.predict_xgb(X_raw, miss)
        return agg.astype(np.float32), sd, hp


def _fit_nan_aware_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    task_type: str,
    seed: int,
    device: torch.device,
    w_tr: np.ndarray | None,
    w_va: np.ndarray | None,
) -> Any:
    """Early-stopped XGBoost with fixed hyperparameters; the blend gains little from tuning it."""
    from xgboost import XGBClassifier, XGBRegressor

    reg = task_type == "regression"
    y_tr, y_va = (np.asarray(y).astype(np.float32 if reg else np.int64) for y in (y_tr, y_va))
    metric = {"regression": "rmse", "binary": "logloss"}.get(task_type, "mlogloss")
    # Many trees per round (one per class) is where the GPU pays off.
    use_gpu = device.type == "cuda" and task_type == "multiclass" and torch.cuda.is_available()
    m = (XGBRegressor if reg else XGBClassifier)(
        n_estimators=3000,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        early_stopping_rounds=50,
        eval_metric=metric,
        random_state=seed,
        device="cuda" if use_gpu else "cpu",
        n_jobs=-1,
    )
    m.fit(
        X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_va, y_va)],
        sample_weight_eval_set=None if w_va is None else [w_va], verbose=False,
    )
    m.set_params(device="cpu")  # inputs at inference are NumPy arrays
    return m


def fit_masked_blend(
    net: TabMReadoutBundle,
    net_name: str,
    train: tuple[np.ndarray, np.ndarray],
    y_tr: np.ndarray,
    val: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    y_va: np.ndarray,
    task_type: str,
    cfg: ResolvedConfig,
    seed: int,
    device: torch.device,
    ohe_slices: list[tuple[int, int]],
    sample_weight_tr: np.ndarray | None = None,
    sample_weight_va: np.ndarray | None = None,
) -> tuple[MaskedBlendReadout, float]:
    """Add an XGBoost to a fitted missing-aware TabM and choose one blending weight on validation.

    `train` is `(X_raw, missing_mask)`, `val` is `(X_model, X_raw, X_ple, missing_mask)`. XGBoost sees the
    training rows plus a copy with `cfg.masked_val_rate` of the cells hidden. The weight minimizes the clean
    and the masked validation loss, each relative to the network alone. Returns the mixed validation loss.
    """
    X_raw, miss = train
    rate = cfg.masked_val_rate
    miss_aug = miss | (np.random.default_rng(seed + 7).random(miss.shape) < rate)
    vm, vr, vp, v_miss = val
    v_hidden = v_miss | (np.random.default_rng(seed + 8).random(v_miss.shape) < rate)

    def _twice(a: np.ndarray | None) -> np.ndarray | None:
        return None if a is None else np.concatenate([a, a])

    xgb = _fit_nan_aware_xgb(
        np.concatenate([_hide_raw(X_raw, miss, ohe_slices), _hide_raw(X_raw, miss_aug, ohe_slices)]),
        np.concatenate([y_tr, y_tr]),
        np.concatenate([_hide_raw(vr, v_miss, ohe_slices), _hide_raw(vr, v_hidden, ohe_slices)]),
        np.concatenate([y_va, y_va]),
        task_type, seed, device, _twice(sample_weight_tr), _twice(sample_weight_va),
    )
    blend = MaskedBlendReadout(net=net, net_name=net_name, xgb_model=xgb, weight=1.0, ohe_slices=ohe_slices)

    y_t = torch.from_numpy(np.asarray(y_va)).to(torch.int64 if task_type == "multiclass" else torch.float32)
    w_va = None if sample_weight_va is None else np.asarray(sample_weight_va, dtype=np.float64)
    grid = np.linspace(0.0, 1.0, 21)
    curves = []
    for m in (v_miss, v_hidden):
        a, _, _ = predict_tabm_bundle(net, vm, device, X_skip=vp, miss_mask=m)
        b = blend.predict_xgb(vr, m)
        curves.append([
            np.average(
                _tabm_eval_sample_loss(
                    torch.from_numpy((w * a + (1.0 - w) * b).astype(np.float32)), y_t, task_type
                ).numpy(),
                weights=w_va,
            )
            for w in grid
        ])
    clean, hidden = np.asarray(curves)
    i = int(np.argmin(clean / max(clean[-1], 1e-12) + hidden / max(hidden[-1], 1e-12)))
    blend.weight = float(grid[i])
    return blend, float(0.5 * (clean[i] + hidden[i]))
