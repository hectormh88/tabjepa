"""Unified self-supervised TabJEPA pretraining engine (SIGReg / SADL + P2A/P2B + Var-T-JEPA)."""

from __future__ import annotations

import copy
import math
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tabjepa.architecture import (
    TabularJEPAEncoder,
    TabularJEPAPredictor,
    VarTJEPAPredictor,
    gather_tokens,
    init_jepa_weights,
)
from tabjepa.config import ResolvedConfig
from tabjepa.objectives import (
    CAREHead,
    ContextInfoBottleneckGate,
    FixedTargetAnchorHead,
    compute_correlation_blocks,
    sample_feature_masks_gpu,
)
from tabjepa.sadl import SADLRegularizer, SIGRegRegularizer, no_dropout


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _warmup_cosine_lr(
    step: int, warmup_steps: int, total_steps: int, ref_lr: float, final_lr: float = 0.0
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return ref_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, float(step - warmup_steps) / float(denom))
    return final_lr + 0.5 * (ref_lr - final_lr) * (1.0 + math.cos(math.pi * prog))


@torch.inference_mode()
def extract_embeddings(
    encoder: TabularJEPAEncoder,
    X_jepa: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """Extract `[N, T, d_model]` embeddings in pure float32 eval mode."""
    encoder.eval()
    encoder.to(device)
    n = len(X_jepa)
    chunks = []
    for st in range(0, n, batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X_jepa[st : st + batch_size], dtype=np.float32)).to(
            device
        )
        zb = encoder(xb).float()
        chunks.append(zb.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def pretrain_tabjepa(
    X_unlabeled_jepa: np.ndarray,
    num_indices: list[int],
    cardinalities: list[tuple[int, int]],
    cfg: ResolvedConfig,
    seed: int,
    device: torch.device,
    verbose: bool = False,
    ple_bins: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Self-supervised pretraining on unlabeled tabular rows."""
    set_all_seeds(seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision(cfg.tf32_matmul_precision)

    D = len(num_indices) + len(cardinalities)
    ctx_enc = TabularJEPAEncoder(
        num_indices=num_indices,
        cardinalities=cardinalities,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
        n_reg_tokens=cfg.n_reg_tokens,
        num_embedding=cfg.num_embedding,
        ple_bins=ple_bins,
        plr_n_frequencies=cfg.plr_n_frequencies,
        plr_freq_sigma=cfg.plr_freq_sigma,
    )
    ctx_enc.apply(init_jepa_weights)
    ctx_enc.to(device)

    tgt_enc = copy.deepcopy(ctx_enc).eval()
    for p in tgt_enc.parameters():
        p.requires_grad = False

    is_variational = cfg.target_loss == "variational"
    if is_variational:
        predictor: TabularJEPAPredictor = VarTJEPAPredictor(
            n_tokens=ctx_enc.n_tokens,
            d_model=cfg.d_model,
            pred_dim=cfg.pred_dim,
            n_layers=cfg.pred_layers,
            n_heads=cfg.pred_heads,
            dim_feedforward=cfg.pred_ff_dim,
            dropout=cfg.pred_dropout,
        )
    else:
        predictor = TabularJEPAPredictor(
            n_tokens=ctx_enc.n_tokens,
            d_model=cfg.d_model,
            pred_dim=cfg.pred_dim,
            n_layers=cfg.pred_layers,
            n_heads=cfg.pred_heads,
            dim_feedforward=cfg.pred_ff_dim,
            dropout=cfg.pred_dropout,
        )
    predictor.apply(init_jepa_weights)
    if isinstance(predictor, VarTJEPAPredictor):
        nn.init.zeros_(predictor.logvar_proj.weight)
        nn.init.zeros_(predictor.logvar_proj.bias)
    predictor.to(device)

    # Modular auxiliary pretraining-only modules
    fs_mode = cfg.feature_suppression
    use_care = fs_mode in ("care", "care_diff")
    use_diff_mask = fs_mode in ("diff_mask", "care_diff")
    use_cib = fs_mode == "cib"
    use_anchor = fs_mode == "anchor"

    aux_modules: list[nn.Module] = []
    care_head = CAREHead(cfg.d_model).to(device) if use_care else None
    if care_head is not None:
        aux_modules.append(care_head)

    anchor_head = (
        FixedTargetAnchorHead(cfg.d_model, num_indices, cardinalities, cfg.n_reg_tokens).to(device)
        if use_anchor
        else None
    )
    if anchor_head is not None:
        aux_modules.append(anchor_head)

    cib_gate = (
        ContextInfoBottleneckGate(cfg.d_model, target_rate=cfg.cib_target_rate).to(device)
        if use_cib
        else None
    )
    if cib_gate is not None:
        aux_modules.append(cib_gate)

    sadl_reg: SADLRegularizer | None = None
    if cfg.anti_collapse in ("sadl", "visreg", "sadl_sigreg"):
        sadl_reg = SADLRegularizer(
            demand_weight=cfg.sadl_demand_weight,
            supply_weight=cfg.sadl_supply_weight if cfg.anti_collapse != "visreg" else 0.0,
            num_proj=cfg.sadl_num_proj,
            visreg_eps=cfg.sadl_visreg_eps,
        ).to(device)

    sigreg_reg: SIGRegRegularizer | None = None
    if cfg.anti_collapse in ("sigreg", "sadl_sigreg"):
        eff_sw = cfg.sigreg_weight * 0.5 if cfg.anti_collapse == "sadl_sigreg" else cfg.sigreg_weight
        sigreg_reg = SIGRegRegularizer(
            num_proj=cfg.sigreg_num_proj,
            weight=eff_sw,
        ).to(device)

    X_arr = np.ascontiguousarray(X_unlabeled_jepa, dtype=np.float32)
    n_samples = len(X_arr)
    stream_limit_bytes = max(0.0, float(cfg.vram_stream_threshold_mb)) * 1024.0 * 1024.0
    use_streaming = (device.type == "cuda") and (float(X_arr.nbytes) > stream_limit_bytes)
    if use_streaming:
        X_buf = torch.from_numpy(X_arr).pin_memory()
        batch_rng = torch.Generator(device="cpu").manual_seed(seed)
    else:
        X_buf = torch.from_numpy(X_arr).to(device)
        batch_rng = torch.Generator(device=device).manual_seed(seed)

    eff_bs = min(cfg.batch_size, max(8, n_samples // 2)) if n_samples < cfg.batch_size else cfg.batch_size
    ipe = max(1, n_samples // eff_bs)

    params = [
        p
        for m in (ctx_enc, predictor, *aux_modules)
        for p in m.parameters()
        if p.requires_grad
    ]
    optimizer = torch.optim.AdamW(params, lr=cfg.pretrain_lr, weight_decay=0.0)

    total_steps = max(1, cfg.pretrain_epochs * ipe)
    warmup_steps = min(total_steps // 2, cfg.pretrain_warmup * ipe)

    mask_rng = torch.Generator(device=device).manual_seed(seed + 10_000)

    min_ctx = max(1, round(D * cfg.mask_min_ctx_share))
    max_ctx = max(min_ctx, round(D * cfg.mask_max_ctx_share))
    min_trgt = max(1, round(D * cfg.mask_min_trgt_share))
    max_trgt = max(min_trgt, round(D * cfg.mask_max_trgt_share))

    ctx_params_data = [p.data for p in ctx_enc.parameters()]
    tgt_params_data = [p.data for p in tgt_enc.parameters()]

    feat_diff_ema = torch.ones(D, device=device, dtype=torch.float32)
    feat_diff_init = torch.zeros(D, device=device, dtype=torch.bool)

    block_ids_t: torch.Tensor | None = None
    if cfg.mask_strategy == "corr_block":
        blk_np = compute_correlation_blocks(
            X_arr,
            num_indices=num_indices,
            cardinalities=cardinalities,
            target_block_size=cfg.corr_block_size,
            seed=seed,
        )
        block_ids_t = torch.from_numpy(blk_np).long().to(device)

    amp_enabled = cfg.use_amp_bf16 and device.type == "cuda"
    history: list[dict[str, float]] = []

    ctx_enc.train()
    predictor.train()
    for m in aux_modules:
        m.train()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    step = 0
    for epoch in range(cfg.pretrain_epochs):
        ep_jepa = 0.0
        ep_reg = 0.0
        ep_k = 0.0
        ep_q = 0.0
        nb = 0

        diff_w: torch.Tensor | None = None
        if use_diff_mask and epoch >= cfg.pretrain_warmup and feat_diff_init.all():
            z_d = (feat_diff_ema - feat_diff_ema.mean()) / (feat_diff_ema.std() + 1e-4)
            p_diff = torch.softmax(z_d, dim=0)
            p_unif = torch.full_like(p_diff, 1.0 / D)
            diff_w = (1.0 - cfg.diff_mask_alpha) * p_unif + cfg.diff_mask_alpha * p_diff

        perm = torch.randperm(
            n_samples,
            device="cpu" if use_streaming else device,
            generator=batch_rng,
        )
        for b_i in range(ipe):
            idx = perm[b_i * eff_bs : (b_i + 1) * eff_bs]
            if len(idx) < 2:
                continue
            batch = X_buf[idx].to(device, non_blocking=True) if use_streaming else X_buf[idx]

            lr_now = _warmup_cosine_lr(step, warmup_steps, total_steps, cfg.pretrain_lr, 0.0)
            for g in optimizer.param_groups:
                g["lr"] = lr_now

            masks_enc, masks_pred = sample_feature_masks_gpu(
                batch_size=len(batch),
                n_features=D,
                min_ctx=min_ctx,
                max_ctx=max_ctx,
                min_trgt=min_trgt,
                max_trgt=max_trgt,
                num_preds=cfg.mask_num_preds,
                device=device,
                rng=mask_rng,
                n_reg_tokens=cfg.n_reg_tokens,
                diff_weights=diff_w,
                block_ids=block_ids_t,
                block_prob=cfg.corr_block_prob,
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
            ):
                with torch.no_grad():
                    h_tgt_full = tgt_enc(batch)

                if cib_gate is not None:
                    ctx_tok = ctx_enc.embed_tokens(batch, masks=masks_enc)
                    ctx_tok_g, _, cib_rate = cib_gate(ctx_tok, training=True)
                    z_ctx = ctx_enc.encode_tokens(ctx_tok_g)
                else:
                    z_ctx = ctx_enc(batch, masks=masks_enc)
                    cib_rate = torch.zeros((), device=device)

                h_tgt_f = h_tgt_full.float()

                if isinstance(predictor, VarTJEPAPredictor):
                    mu_hid, logvar_hid, mu_vis = predictor.forward_variational(
                        z_ctx, masks_enc, masks_pred
                    )
                    h_tgt_norm = F.layer_norm(h_tgt_f, (cfg.d_model,))
                    h_tgt_hid = gather_tokens(h_tgt_norm, masks_pred)
                    sq_err = (mu_hid.float() - h_tgt_hid).square()
                    var_p = logvar_hid.float().exp()
                    nll = 0.5 * (sq_err / var_p + logvar_hid.float())
                    per_tok_err = (nll * var_p.detach().pow(0.5)).mean(dim=-1)
                    hid_loss = per_tok_err.mean() + 0.01 * logvar_hid.float().square().mean()
                    if cfg.visible_weight > 0.0:
                        h_tgt_vis = gather_tokens(h_tgt_norm, masks_enc).repeat(
                            len(masks_pred), 1, 1
                        )
                        vis_loss = F.l1_loss(mu_vis.float(), h_tgt_vis)
                    else:
                        vis_loss = torch.zeros((), device=device)
                    z_pred_hid = mu_hid
                else:
                    if cfg.visible_weight > 0.0:
                        z_pred_hid, z_pred_vis = predictor.forward_all(z_ctx, masks_enc, masks_pred)
                    else:
                        z_pred_hid = predictor(z_ctx, masks_enc, masks_pred)
                        z_pred_vis = None

                    if cfg.target_loss == "ln_l1":
                        h_tgt_norm = F.layer_norm(h_tgt_f, (cfg.d_model,))
                        h_tgt_hid = gather_tokens(h_tgt_norm, masks_pred)
                        per_tok_err = (z_pred_hid.float() - h_tgt_hid).abs().mean(dim=-1)
                        hid_loss = per_tok_err.mean()
                        if cfg.visible_weight > 0.0 and z_pred_vis is not None:
                            h_tgt_vis = gather_tokens(h_tgt_norm, masks_enc).repeat(
                                len(masks_pred), 1, 1
                            )
                            vis_loss = F.l1_loss(z_pred_vis.float(), h_tgt_vis)
                        else:
                            vis_loss = torch.zeros((), device=device)
                    else:
                        h_tgt_hid = gather_tokens(h_tgt_f, masks_pred)
                        per_tok_err = (z_pred_hid.float() - h_tgt_hid).square().mean(dim=-1)
                        hid_loss = per_tok_err.mean()
                        if cfg.visible_weight > 0.0 and z_pred_vis is not None:
                            h_tgt_vis = gather_tokens(h_tgt_f, masks_enc).repeat(
                                len(masks_pred), 1, 1
                            )
                            vis_loss = F.mse_loss(z_pred_vis.float(), h_tgt_vis)
                        else:
                            vis_loss = torch.zeros((), device=device)

                jepa_loss = hid_loss + cfg.visible_weight * vis_loss

                if use_diff_mask:
                    with torch.no_grad():
                        m_cat = (torch.cat(masks_pred, dim=0) - cfg.n_reg_tokens).reshape(-1)
                        valid = (m_cat >= 0) & (m_cat < D)
                        m_v = m_cat[valid]
                        e_v = per_tok_err.detach().reshape(-1)[valid]
                        s_sum = torch.zeros(D, device=device, dtype=torch.float32)
                        s_cnt = torch.zeros(D, device=device, dtype=torch.float32)
                        s_sum.scatter_add_(0, m_v, e_v)
                        s_cnt.scatter_add_(0, m_v, torch.ones_like(e_v))
                        seen = s_cnt > 0
                        first = seen & (~feat_diff_init)
                        if first.any():
                            feat_diff_ema[first] = s_sum[first] / s_cnt[first]
                            feat_diff_init[first] = True
                        upd = seen & feat_diff_init
                        if upd.any():
                            feat_diff_ema[upd] = (
                                cfg.diff_mask_ema * feat_diff_ema[upd]
                                + (1.0 - cfg.diff_mask_ema) * (s_sum[upd] / s_cnt[upd])
                            )

                care_loss = torch.zeros((), device=device)
                if care_head is not None:
                    with torch.no_grad():
                        err_d = per_tok_err.detach()
                        y_hard = (err_d > err_d.median()).float()
                    care_loss = F.binary_cross_entropy_with_logits(
                        care_head(z_pred_hid.float()), y_hard
                    )

                anchor_loss = (
                    anchor_head.compute_loss(z_pred_hid, masks_pred, batch)
                    if anchor_head is not None
                    else torch.zeros((), device=device)
                )

                # Full unmasked view for SADL and/or SIGReg
                h_full = z_full = None
                if sadl_reg is not None or sigreg_reg is not None:
                    sb = cfg.sadl_full_batch_size
                    fb = batch[:sb] if (sb > 0 and sb < len(batch)) else batch
                    if cfg.use_no_dropout_reg:
                        with no_dropout(ctx_enc):
                            z_full, h_full = ctx_enc(fb, masks=None, return_h=True)
                    else:
                        z_full, h_full = ctx_enc(fb, masks=None, return_h=True)

            total_loss = jepa_loss
            if care_head is not None:
                total_loss = total_loss + cfg.care_weight * care_loss
            if anchor_head is not None:
                total_loss = total_loss + cfg.anchor_weight * anchor_loss
            if cib_gate is not None:
                total_loss = total_loss + cfg.cib_beta * cib_rate

            reg_val = 0.0
            sadl_out = None
            if sadl_reg is not None and h_full is not None and z_full is not None:
                sadl_out = sadl_reg(
                    h_full, z_full, demand_only=(cfg.anti_collapse == "visreg")
                )
                total_loss = total_loss + sadl_out["loss"]
                reg_val += float(sadl_out["loss"].detach().item())

            if sigreg_reg is not None and z_full is not None:
                sig_loss = sigreg_reg(z_full)
                total_loss = total_loss + sig_loss
                reg_val += float(sig_loss.detach().item())

            if not torch.isfinite(total_loss):
                raise FloatingPointError(
                    f"Non-finite pretraining loss at epoch {epoch + 1}, step {step}"
                )

            total_loss.backward()
            if cfg.grad_clip_value > 0:
                torch.nn.utils.clip_grad_value_(ctx_enc.parameters(), cfg.grad_clip_value)
            optimizer.step()

            # EMA target encoder update
            m_ema = cfg.ema_start + min(step, total_steps) * (cfg.ema_end - cfg.ema_start) / max(
                1, total_steps
            )
            with torch.no_grad():
                torch._foreach_mul_(tgt_params_data, m_ema)
                torch._foreach_add_(tgt_params_data, ctx_params_data, alpha=1.0 - m_ema)

            ep_jepa += float(jepa_loss.detach().item())
            ep_reg += reg_val
            if sadl_out is not None:
                ep_k += float(sadl_out["supply_k"].item())
                ep_q += float(sadl_out["demand_q"].item())
            nb += 1
            step += 1

        row = {
            "epoch": float(epoch + 1),
            "jepa_loss": ep_jepa / max(1, nb),
            "reg_loss": ep_reg / max(1, nb),
            "sadl_loss": ep_reg / max(1, nb),
            "supply_k": ep_k / max(1, nb),
            "demand_q": ep_q / max(1, nb),
        }
        history.append(row)
        if verbose and ((epoch + 1) % max(1, cfg.pretrain_epochs // 5) == 0 or epoch == 0):
            print(
                f"  [Pretrain {epoch + 1:3d}/{cfg.pretrain_epochs}] "
                f"jepa={row['jepa_loss']:.4f} | reg({cfg.anti_collapse})={row['reg_loss']:.4f}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    ctx_enc.eval()
    tgt_enc.eval()
    predictor.eval()

    return {
        "context_encoder": ctx_enc,
        "target_encoder": tgt_enc,
        "predictor": predictor,
        "pretrain_time_sec": float(elapsed),
        "used_streaming": bool(use_streaming),
        "history": history,
    }
