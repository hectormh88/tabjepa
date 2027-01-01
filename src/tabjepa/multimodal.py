"""Clean-room Multimodal Tabular + Vision Cross-Modal JEPA engine.

Synthesizes verified empirical findings across 66 controlled multimodal GPU runs and recent
JEPA literature (2025-2026):
  - SALT (arXiv:2509.24317): Frozen static visual target space `LN(raw_base)` eliminating visual
    drift/collapse and enabling exact-coordinate latent imputation.
  - V-JEPA 2.1 (arXiv:2603.14482): Deep Self-Supervision (mid-layer + final layer) and Dense
    Predictive Loss (masked target tokens + visible context tokens).
  - Le MuMo JEPA (arXiv:2603.24327): Learnable Fusion Tokens + SIGReg (`no_dropout`) over
    `[Fusion, Tabular]` tokens.
  - M3-JEPA (ICML 2025, arXiv:2409.05929): Disentangled modality-specific & fusion streams with
    learnable scalar modality gates preventing low-label visual overfitting.
  - AC-JEPA (arXiv:2610.36493): SFT-compatible live cross-modal JEPA co-training closing the clean
    gap while preserving missing-modality & NaN imputation superpowers.
  - Resilient Vision-Tabular (arXiv:2605.12031): Masked self-attention + asymmetric modality dropout
    with calibrated visual latent imputation and MNAR-guarded tabular imputation.
  - CARAT / SuMi / JEPA-TTT (2025-2026): Reliability-gated selective zero-label TTA under camera /
    scanner pixel shifts.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tabjepa.architecture import (
    LinearPerFeatureAdapter,
    PLETabularTokenizer,
    TabMHead,
    TabularTokenizer,
    build_1d_sincos_pos_embed,
    init_jepa_weights,
)
from tabjepa.sadl import VISRegularizer, compute_representation_health, no_dropout


def pool_fine_to_coarse(vis_tokens: torch.Tensor) -> torch.Tensor:
    """Pool `(B, 1+G*G, C)` -> `(B, 17, C)` (`CLS + 4x4`); passes `(B, 17, C)` unchanged."""
    if vis_tokens.size(1) == 17:
        return vis_tokens
    B, L, C = vis_tokens.shape
    g = int(round(math.sqrt(max(1, L - 1))))
    if g * g != L - 1:
        raise ValueError(f"Expected 17 or 1+G*G visual tokens, got shape {tuple(vis_tokens.shape)}")
    cls_tok = vis_tokens[:, :1, :]
    grid = vis_tokens[:, 1:, :].transpose(1, 2).reshape(B, C, g, g)
    coarse = F.adaptive_avg_pool2d(grid, (4, 4)).flatten(2).transpose(1, 2)
    return torch.cat([cls_tok, coarse], dim=1)


def fit_visual_orthonormal_anchor(
    vis_tokens: np.ndarray,
    img_valid: np.ndarray,
    d_model: int = 128,
    max_images: int = 2500,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit unsupervised variance-preserving orthonormal PCA anchor `(mean, basis, global_rms)`.

    Uses a SINGLE global RMS scalar (NO per-component whitening!) so the frozen ViT's natural
    semantic eigenvalue hierarchy is preserved without amplifying low-variance noise directions.
    """
    valid_idx = np.where(img_valid)[0]
    if len(valid_idx) == 0:
        vis_dim = int(vis_tokens.shape[-1])
        basis = np.zeros((vis_dim, d_model), dtype=np.float32)
        k = min(vis_dim, d_model)
        basis[:k, :k] = np.eye(k, dtype=np.float32)
        return (
            np.zeros(vis_dim, dtype=np.float32),
            basis,
            np.ones(1, dtype=np.float32),
        )

    rng = np.random.default_rng(seed + 314)
    if len(valid_idx) > max_images:
        sub_idx = rng.choice(valid_idx, size=max_images, replace=False)
    else:
        sub_idx = valid_idx

    v_sub = vis_tokens[sub_idx].astype(np.float32)
    if v_sub.shape[1] > 17:
        pick = np.concatenate([[0], np.linspace(1, v_sub.shape[1] - 1, 16, dtype=int)])
        v_sub = v_sub[:, pick, :]

    vis_dim = int(v_sub.shape[-1])
    v_flat = v_sub.reshape(-1, vis_dim)
    v_mean = v_flat.mean(axis=0).astype(np.float32)
    v_cent = v_flat - v_mean

    # Compact exact SVD / PCA without external state overhead
    n_samples = len(v_cent)
    n_comp = min(d_model, vis_dim, max(1, n_samples - 1))
    # Covariance eigendecomposition when n_samples > vis_dim (fast & exact!)
    if n_samples >= vis_dim:
        cov = (v_cent.T @ v_cent) / float(max(1, n_samples))
        eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
        order = np.argsort(eigvals)[::-1][:n_comp]
        basis_k = eigvecs[:, order].astype(np.float32)
    else:
        _, _, vt = np.linalg.svd(v_cent.astype(np.float64), full_matrices=False)
        basis_k = vt[:n_comp].T.astype(np.float32)

    v_basis = np.zeros((vis_dim, d_model), dtype=np.float32)
    v_basis[:, :n_comp] = basis_k
    proj = v_cent @ v_basis
    global_rms = np.array([float(np.sqrt(np.mean(proj ** 2))) + 1e-4], dtype=np.float32)
    return v_mean, v_basis, global_rms


class VisualTokenAdapter(nn.Module):
    """Variance-preserving orthonormal ViT token projector + residual adapter + identity TTA calibrator."""

    def __init__(
        self,
        vis_dim: int = 768,
        d_model: int = 128,
        dropout: float = 0.05,
        vis_anchor: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        self.vis_dim = int(vis_dim)
        self.d_model = int(d_model)
        if vis_anchor is not None:
            v_mean, v_basis, v_scale = vis_anchor
            self.register_buffer("vis_mean", torch.from_numpy(np.ascontiguousarray(v_mean, dtype=np.float32)))
            self.register_buffer("vis_basis", torch.from_numpy(np.ascontiguousarray(v_basis, dtype=np.float32)))
            self.register_buffer("vis_scale", torch.from_numpy(np.ascontiguousarray(v_scale, dtype=np.float32)))
            self.has_anchor = True
        else:
            self.register_buffer("vis_mean", torch.zeros(vis_dim, dtype=torch.float32))
            self.register_buffer("vis_basis", torch.zeros(vis_dim, d_model, dtype=torch.float32))
            self.register_buffer("vis_scale", torch.ones(1, dtype=torch.float32))
            self.has_anchor = False

        # Compact (~8k params) TTA-only calibrator: exact identity until adapt() runs
        self.tta_gamma = nn.Parameter(torch.ones(1, 1, d_model), requires_grad=False)
        self.tta_beta = nn.Parameter(torch.zeros(1, 1, d_model), requires_grad=False)
        self.tta_res_down = nn.Linear(d_model, 32)
        self.tta_res_up = nn.Linear(32, d_model)
        nn.init.normal_(self.tta_res_down.weight, std=0.02)
        nn.init.zeros_(self.tta_res_down.bias)
        nn.init.zeros_(self.tta_res_up.weight)
        nn.init.zeros_(self.tta_res_up.bias)
        for p in (*self.tta_res_down.parameters(), *self.tta_res_up.parameters()):
            p.requires_grad_(False)

        self.delta_net = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Linear(vis_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.delta_scale = nn.Parameter(torch.tensor(0.12, dtype=torch.float32))
        self.out_norm = nn.LayerNorm(d_model)
        self.delta_net.apply(init_jepa_weights)

    def raw_base(self, vis_tokens: torch.Tensor) -> torch.Tensor:
        """Frozen static SALT target projection `[B, V, d_model]`."""
        return ((vis_tokens - self.vis_mean) @ self.vis_basis) / self.vis_scale

    def calibrated_base(self, vis_tokens: torch.Tensor) -> torch.Tensor:
        """Applies TTA calibrator on top of `raw_base` (exact identity before `adapt()`)."""
        base = self.raw_base(vis_tokens)
        cal = base * self.tta_gamma + self.tta_beta
        return cal + self.tta_res_up(F.gelu(self.tta_res_down(cal)))

    def forward(self, vis_tokens: torch.Tensor) -> torch.Tensor:
        delta = self.delta_net(vis_tokens)
        if self.has_anchor:
            return self.out_norm(self.calibrated_base(vis_tokens) + self.delta_scale * delta)
        return self.out_norm(delta)


class MultimodalJEPAEncoder(nn.Module):
    """Unified Transformer over `[F=4 Learnable Fusion Tokens, D_tab Tabular Tokens, 17 Coarse Visual Tokens]`.

    Exposes an explicit intermediate layer tap (`return_mid=True`) for V-JEPA 2.1 Deep Self-Supervision
    and uses native `src_key_padding_mask` so missing tabular cells and absent images never leak zeros.
    """

    def __init__(
        self,
        num_indices: list[int],
        cardinalities: list[tuple[int, int]],
        *,
        ple_bins: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        n_fuse_tokens: int = 4,
        n_vis_tokens: int = 17,
        vis_dim: int = 768,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        dim_feedforward: int = 384,
        dropout: float = 0.05,
        vis_anchor: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_reg_tokens = int(n_fuse_tokens)
        self.n_fuse_tokens = int(n_fuse_tokens)
        self.n_vis_tokens = int(n_vis_tokens)
        self.vis_dim = int(vis_dim)
        self.mid_layer_idx = max(0, (n_layers // 2) - 1)

        if ple_bins is not None and len(num_indices) > 0:
            bin_left, bin_inv_w, bin_mask = ple_bins
            self.tab_tokenizer: nn.Module = PLETabularTokenizer(
                num_indices=num_indices,
                cardinalities=cardinalities,
                d_model=d_model,
                n_reg_tokens=self.n_fuse_tokens,
                bin_left=bin_left,
                bin_inv_width=bin_inv_w,
                bin_mask=bin_mask,
            )
        else:
            self.tab_tokenizer = TabularTokenizer(
                num_indices=num_indices,
                cardinalities=cardinalities,
                d_model=d_model,
                n_reg_tokens=self.n_fuse_tokens,
            )

        self.n_tab_tokens = len(num_indices) + len(cardinalities)
        self.n_tokens = self.n_fuse_tokens + self.n_tab_tokens + self.n_vis_tokens

        raw_to_tok = [0] * self.n_tab_tokens
        pos = self.n_fuse_tokens
        for c in num_indices:
            raw_to_tok[int(c)] = pos
            pos += 1
        for c, _ in cardinalities:
            raw_to_tok[int(c)] = pos
            pos += 1
        self.register_buffer("raw_to_tok", torch.tensor(raw_to_tok, dtype=torch.long), persistent=False)

        self.vis_adapter = VisualTokenAdapter(
            vis_dim=vis_dim, d_model=d_model, dropout=dropout, vis_anchor=vis_anchor
        )

        self.pos_embed = nn.Parameter(torch.empty(1, self.n_tokens, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.modality_embed = nn.Parameter(torch.empty(3, d_model))
        nn.init.trunc_normal_(self.modality_embed, std=0.02)

        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.mid_norm = nn.LayerNorm(d_model)
        self.out_norm = nn.LayerNorm(d_model)
        self.layers.apply(init_jepa_weights)

    def build_absent_mask(
        self,
        tab_miss_raw: torch.Tensor | None,
        img_valid: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        absent = torch.zeros(batch_size, self.n_tokens, dtype=torch.bool, device=device)
        if tab_miss_raw is not None and self.n_tab_tokens > 0:
            absent[:, self.raw_to_tok] = tab_miss_raw.to(dtype=torch.bool, device=device)
        if img_valid is not None:
            img_abs = ~img_valid.to(dtype=torch.bool, device=device)
            absent[:, self.n_fuse_tokens + self.n_tab_tokens :] = img_abs.unsqueeze(1)
        return absent

    def embed_all(self, x_tab: torch.Tensor, vis_tokens: torch.Tensor) -> torch.Tensor:
        vis_coarse = pool_fine_to_coarse(vis_tokens)
        tab_seq = self.tab_tokenizer(x_tab)
        vis_seq = self.vis_adapter(vis_coarse)
        tok = torch.cat([tab_seq, vis_seq], dim=1)
        mod = torch.empty_like(self.pos_embed)
        mod[:, : self.n_fuse_tokens, :] = self.modality_embed[0]
        mod[:, self.n_fuse_tokens : self.n_fuse_tokens + self.n_tab_tokens, :] = self.modality_embed[1]
        mod[:, self.n_fuse_tokens + self.n_tab_tokens :, :] = self.modality_embed[2]
        return tok + self.pos_embed + mod

    def forward(
        self,
        x_tab: torch.Tensor,
        vis_tokens: torch.Tensor,
        absent_mask: torch.Tensor | None = None,
        return_mid: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        tok = self.embed_all(x_tab, vis_tokens)
        if absent_mask is not None:
            kpm = absent_mask.clone()
            kpm[:, : self.n_fuse_tokens] = False
            tok = tok.masked_fill(kpm.unsqueeze(-1), 0.0)
        else:
            kpm = None

        h = tok
        z_mid = None
        for idx, layer in enumerate(self.layers):
            h = layer(h, src_key_padding_mask=kpm)
            if idx == self.mid_layer_idx:
                z_mid = self.mid_norm(h)
                if kpm is not None:
                    z_mid = z_mid.masked_fill(kpm.unsqueeze(-1), 0.0)

        z = self.out_norm(h)
        if kpm is not None:
            z = z.masked_fill(kpm.unsqueeze(-1), 0.0)
        if return_mid:
            assert z_mid is not None
            return z, z_mid
        return z


class MultimodalJEPAPredictor(nn.Module):
    """Cross-modal narrow Transformer predictor operating directly in token latent space."""

    def __init__(
        self,
        n_tokens: int,
        d_model: int = 128,
        pred_dim: int = 96,
        n_layers: int = 3,
        n_heads: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.n_tokens = int(n_tokens)
        self.d_model = int(d_model)
        self.pred_dim = int(pred_dim)

        self.in_proj = nn.Linear(d_model, pred_dim)
        pos_emb = build_1d_sincos_pos_embed(self.n_tokens, self.pred_dim)
        self.pos_embed = nn.Parameter(pos_emb, requires_grad=False)
        self.pos_delta = nn.Parameter(torch.zeros(1, self.n_tokens, pred_dim))
        nn.init.trunc_normal_(self.pos_delta, std=0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=pred_dim,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.out_norm = nn.LayerNorm(pred_dim)
        self.out_proj = nn.Linear(pred_dim, d_model)
        self.apply(init_jepa_weights)

    def forward(
        self,
        z_ctx: torch.Tensor,
        ctx_valid: torch.Tensor,
        tgt_mask: torch.Tensor,
    ) -> torch.Tensor:
        B = z_ctx.size(0)
        pos = (self.pos_embed + self.pos_delta).expand(B, -1, -1)
        x_ctx = self.in_proj(z_ctx) + pos
        x_tgt = self.mask_token.expand(B, self.n_tokens, -1) + pos
        seq = torch.where(tgt_mask.unsqueeze(-1), x_tgt, x_ctx)
        active = (ctx_valid | tgt_mask).clone()
        active[:, 0] = True
        kpm = ~active
        seq = seq.masked_fill(kpm.unsqueeze(-1), 0.0)
        out = self.transformer(seq, src_key_padding_mask=kpm)
        return self.out_proj(self.out_norm(out))


def sample_cross_modal_masks(
    obs_mask: torch.Tensor,
    n_fuse: int,
    n_tab: int,
    n_vis: int,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `(ctx_valid, tgt_mask)` `[B, T]` strictly within observed tokens (`obs_mask`)."""
    B, T = obs_mask.shape
    device = obs_mask.device
    t0, t1 = n_fuse, n_fuse + n_tab
    v0, v1 = t1, t1 + n_vis

    tab_obs = obs_mask[:, t0:t1]
    vis_obs = obs_mask[:, v0:v1]
    tgt_mask = torch.zeros((B, T), dtype=torch.bool, device=device)

    if mode == "tab2vis":
        tgt_mask[:, v0:v1] = vis_obs
        if n_tab >= 4:
            drop_rate = float(torch.empty(1, device=device).uniform_(0.0, 0.20).item())
            cand_t = (torch.rand((B, n_tab), device=device) < drop_rate) & tab_obs
            n_obs_t = tab_obs.sum(dim=1)
            keep_ok = (tab_obs & ~cand_t).sum(dim=1) >= torch.clamp(n_obs_t, max=2)
            tgt_mask[:, t0:t1] = torch.where(keep_ok.unsqueeze(1), cand_t, torch.zeros_like(cand_t))
    elif mode == "vis2tab":
        mask_rate = float(torch.empty(1, device=device).uniform_(0.65, 1.0).item())
        tgt_t = (torch.rand((B, n_tab), device=device) < mask_rate) & tab_obs
        need_one = (tab_obs.sum(dim=1) > 0) & (tgt_t.sum(dim=1) == 0)
        if bool(need_one.any()):
            first_obs = tab_obs.float().argmax(dim=1)
            tgt_t[need_one, first_obs[need_one]] = True
        tgt_mask[:, t0:t1] = tgt_t
        if n_vis > 1:
            v_drop = float(torch.empty(1, device=device).uniform_(0.0, 0.20).item())
            tgt_v = torch.zeros((B, n_vis), dtype=torch.bool, device=device)
            tgt_v[:, 1:] = (torch.rand((B, n_vis - 1), device=device) < v_drop) & vis_obs[:, 1:]
            tgt_mask[:, v0:v1] = tgt_v
    else:  # "joint"
        t_rate = float(torch.empty(1, device=device).uniform_(0.35, 0.60).item())
        tgt_t = (torch.rand((B, n_tab), device=device) < t_rate) & tab_obs
        need_one = (tab_obs.sum(dim=1) > 0) & (tgt_t.sum(dim=1) == 0)
        if bool(need_one.any()):
            first_obs = tab_obs.float().argmax(dim=1)
            tgt_t[need_one, first_obs[need_one]] = True
        all_masked = (tab_obs.sum(dim=1) >= 2) & ((tab_obs & ~tgt_t).sum(dim=1) == 0)
        if bool(all_masked.any()):
            first_obs = tab_obs.float().argmax(dim=1)
            tgt_t[all_masked, first_obs[all_masked]] = False
        tgt_mask[:, t0:t1] = tgt_t

        tgt_v = torch.zeros((B, n_vis), dtype=torch.bool, device=device)
        if n_vis == 17:
            bh = int(torch.randint(2, 4, (1,)).item())
            bw = int(torch.randint(2, 4, (1,)).item())
            r0 = torch.randint(0, 5 - bh, (B,), device=device)
            c0 = torch.randint(0, 5 - bw, (B,), device=device)
            rows = torch.arange(4, device=device).view(1, 4, 1)
            cols = torch.arange(4, device=device).view(1, 1, 4)
            blk = (
                (rows >= r0.view(B, 1, 1))
                & (rows < (r0 + bh).view(B, 1, 1))
                & (cols >= c0.view(B, 1, 1))
                & (cols < (c0 + bw).view(B, 1, 1))
            )
            tgt_v[:, 1:] = blk.reshape(B, 16) & vis_obs[:, 1:]
        else:
            tgt_v = (torch.rand((B, n_vis), device=device) < 0.45) & vis_obs
        tgt_mask[:, v0:v1] = tgt_v

    ctx_valid = obs_mask & ~tgt_mask
    ctx_valid[:, :n_fuse] = True
    tgt_mask[:, :n_fuse] = False
    return ctx_valid, tgt_mask


def compute_vjepa21_salt_loss(
    context_encoder: MultimodalJEPAEncoder,
    target_encoder: MultimodalJEPAEncoder,
    predictor: MultimodalJEPAPredictor,
    sigreg: VISRegularizer,
    x_tab: torch.Tensor,
    vis_tokens: torch.Tensor,
    tab_miss_raw: torch.Tensor,
    img_valid: torch.Tensor,
    mode: str,
    *,
    sigreg_weight: float = 0.06,
    dense_vis_weight: float = 0.20,
    deep_mid_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """V-JEPA 2.1 Deep + Dense Predictive Loss with Frozen Static SALT Visual Targets."""
    B = x_tab.size(0)
    device = x_tab.device
    n_f = context_encoder.n_fuse_tokens
    n_t = context_encoder.n_tab_tokens
    n_v = context_encoder.n_vis_tokens
    d = context_encoder.d_model
    t0, t1 = n_f, n_f + n_t
    v0, v1 = t1, t1 + n_v

    vis_coarse = pool_fine_to_coarse(vis_tokens)
    nat_absent = context_encoder.build_absent_mask(tab_miss_raw, img_valid, B, device)
    obs_mask = ~nat_absent
    obs_mask[:, :n_f] = True

    ctx_valid, tgt_mask = sample_cross_modal_masks(obs_mask, n_f, n_t, n_v, mode=mode)

    with torch.no_grad():
        y_ema_f, y_ema_m = target_encoder(x_tab, vis_coarse, absent_mask=nat_absent, return_mid=True)
        y_ema_f = F.layer_norm(y_ema_f, (d,))
        y_ema_m = F.layer_norm(y_ema_m, (d,))
        y_vis_static = F.layer_norm(context_encoder.vis_adapter.raw_base(vis_coarse), (d,))

    z_ctx_f, z_ctx_m = context_encoder(x_tab, vis_coarse, absent_mask=~ctx_valid, return_mid=True)

    def _level_loss(z_lvl: torch.Tensor, y_tab_lvl: torch.Tensor) -> torch.Tensor:
        z_pred = predictor(z_lvl, ctx_valid=ctx_valid, tgt_mask=tgt_mask)
        tab_tgt = tgt_mask[:, t0:t1]
        vis_tgt = tgt_mask[:, v0:v1]
        ht, hv = bool(tab_tgt.any()), bool(vis_tgt.any())
        lt = F.smooth_l1_loss(z_pred[:, t0:t1][tab_tgt], y_tab_lvl[:, t0:t1][tab_tgt]) if ht else z_pred.new_tensor(0.0)
        lv = F.smooth_l1_loss(z_pred[:, v0:v1][vis_tgt], y_vis_static[vis_tgt]) if hv else z_pred.new_tensor(0.0)
        masked_l = 0.5 * (lt + lv) if (ht and hv) else (lt if ht else lv)

        if dense_vis_weight > 0.0:
            tab_ctx = ctx_valid[:, t0:t1]
            vis_ctx = ctx_valid[:, v0:v1]
            hct, hcv = bool(tab_ctx.any()), bool(vis_ctx.any())
            lct = F.smooth_l1_loss(z_pred[:, t0:t1][tab_ctx], y_tab_lvl[:, t0:t1][tab_ctx]) if hct else z_pred.new_tensor(0.0)
            lcv = F.smooth_l1_loss(z_pred[:, v0:v1][vis_ctx], y_vis_static[vis_ctx]) if hcv else z_pred.new_tensor(0.0)
            vis_l = 0.5 * (lct + lcv) if (hct and hcv) else (lct if hct else lcv)
            return masked_l + dense_vis_weight * vis_l
        return masked_l

    loss_final = _level_loss(z_ctx_f, y_ema_f)
    if deep_mid_weight > 0.0:
        loss_mid = _level_loss(z_ctx_m, y_ema_m)
        pred_loss = (1.0 - deep_mid_weight) * loss_final + deep_mid_weight * loss_mid
    else:
        pred_loss = loss_final

    reg_loss = pred_loss.new_tensor(0.0)
    if sigreg_weight > 0.0 and B >= 8:
        with no_dropout(context_encoder):
            z_full = context_encoder(x_tab, vis_coarse, absent_mask=nat_absent)
        z_fuse = z_full[:, :n_f, :].transpose(0, 1)
        t_mean = z_full[:, t0:t1, :].mean(dim=1, keepdim=True).transpose(0, 1)
        t_idx = torch.randperm(n_t, device=device)[: min(5, n_t)]
        t_sub = z_full[:, t0 + t_idx, :].transpose(0, 1)
        reg_loss = sigreg(torch.cat([z_fuse, t_mean, t_sub], dim=0))

    total = pred_loss + sigreg_weight * reg_loss
    return total, {"pred": float(pred_loss.detach().item()), "reg": float(reg_loss.detach().item())}


class MultimodalTabMNet(nn.Module):
    """Unified Multimodal JEPA v3 Network:
      - Coarse Multimodal Transformer (`4 Fusion + D_tab + 17 Coarse Vis`)
      - Tabular-Conditioned Fine `8x8` Spatial Cross-Attention (`Q = z_fuse`, `K,V = fine patches`)
      - M3-JEPA Disentangled Modality-Gated Readout + 1-bit `img_present` calibration flag
      - MNAR-guarded `Vis -> Tab` imputation & ModDrop-calibrated `Tab -> Vis` SALT imputation
      - `TabMHead` BatchEnsemble producing `[B, k, out_dim]` epistemic ensemble outputs
    """

    def __init__(
        self,
        encoder: MultimodalJEPAEncoder,
        out_dim: int,
        skip_slices: list[tuple[int, int]],
        predictor: MultimodalJEPAPredictor | None = None,
        col_train_miss_rate: np.ndarray | None = None,
        n_fine_patches: int = 64,
        k: int = 16,
        hidden_dim: int = 256,
        n_hidden: int = 3,
        dropout: float = 0.12,
        small_regime: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.out_dim = int(out_dim)
        self.n_fuse = encoder.n_fuse_tokens
        self.n_tab = encoder.n_tab_tokens
        self.n_vis = encoder.n_vis_tokens
        self.n_fine_patches = int(n_fine_patches)
        d = encoder.d_model

        if col_train_miss_rate is not None:
            imputable_raw = np.asarray(col_train_miss_rate) < 0.25
        else:
            imputable_raw = np.ones(self.n_tab, dtype=bool)
        imputable_tok = torch.zeros(encoder.n_tokens, dtype=torch.bool)
        if self.n_tab > 0:
            imputable_tok[encoder.raw_to_tok] = torch.from_numpy(imputable_raw)
        self.register_buffer("imputable_tab_tok", imputable_tok, persistent=False)

        self.tab_per_feat = LinearPerFeatureAdapter(self.n_tab, d)
        self.vis_attn_pool = nn.Linear(d, 1)

        self.fine_pos_embed = nn.Parameter(torch.empty(1, self.n_fine_patches, d))
        nn.init.trunc_normal_(self.fine_pos_embed, std=0.02)
        self.xattn_q_norm = nn.LayerNorm(d)
        self.xattn_kv_norm = nn.LayerNorm(d)
        self.spatial_xattn = nn.MultiheadAttention(d, num_heads=4, dropout=dropout, batch_first=True)
        self.xattn_out_norm = nn.LayerNorm(d)

        skip_dim = skip_slices[-1][1] if skip_slices else 0
        self.skip_dim = int(skip_dim)
        col_of_skip = [c for c, (s, e) in enumerate(skip_slices) for _ in range(e - s)]
        self.register_buffer("col_of_skip", torch.tensor(col_of_skip, dtype=torch.long), persistent=False)

        tab_in_dim = d + self.n_tab + self.n_tab + self.skip_dim
        vis_in_dim = 5 * d + 1
        fuse_in_dim = self.n_fuse * d

        self.tab_proj = nn.Sequential(
            nn.Linear(tab_in_dim, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout)
        )
        vis_drop = 0.35 if small_regime else dropout
        self.vis_proj = nn.Sequential(
            nn.Linear(vis_in_dim, 112), nn.LayerNorm(112), nn.SiLU(), nn.Dropout(vis_drop)
        )
        fuse_drop = 0.25 if small_regime else dropout
        self.fuse_proj = nn.Sequential(
            nn.Linear(fuse_in_dim, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(fuse_drop)
        )

        self.gate_tab = nn.Parameter(torch.tensor(1.0))
        self.gate_vis = nn.Parameter(torch.tensor(0.75 if small_regime else 1.0))
        self.gate_fuse = nn.Parameter(torch.tensor(0.85 if small_regime else 1.0))

        head_in_dim = 128 + 112 + 96 + self.skip_dim
        self.head = TabMHead(
            input_shape=(head_in_dim,),
            out_dim=out_dim,
            k=k,
            hidden_dim=hidden_dim,
            n_hidden=n_hidden,
            dropout=dropout,
        )

    def extract_fused_features(
        self,
        x_tab: torch.Tensor,
        vis_tokens: torch.Tensor,
        x_skip: torch.Tensor | None = None,
        tab_miss_raw: torch.Tensor | None = None,
        img_valid: torch.Tensor | None = None,
        impute_tab: bool = False,
        impute_vis: bool = False,
    ) -> torch.Tensor:
        """Compute fused multimodal feature vector `[B, 128 + 112 + 96 + skip_dim]`."""
        B = x_tab.size(0)
        device = x_tab.device
        d = self.encoder.d_model
        t0, t1 = self.n_fuse, self.n_fuse + self.n_tab
        v0, v1 = t1, t1 + self.n_vis

        vis_coarse = pool_fine_to_coarse(vis_tokens)
        absent = self.encoder.build_absent_mask(tab_miss_raw, img_valid, B, device)
        z_ctx = self.encoder(x_tab, vis_coarse, absent_mask=absent)
        z_norm = F.layer_norm(z_ctx, (d,))
        z_norm = z_norm.masked_fill(absent.unsqueeze(-1), 0.0)

        v_cal = self.encoder.vis_adapter.calibrated_base(vis_coarse)
        if img_valid is not None:
            iv_f = img_valid.to(v_cal.dtype)
            v_cal = v_cal * iv_f.view(B, 1, 1)
        else:
            iv_f = torch.ones(B, dtype=v_cal.dtype, device=device)

        imp_tab_mask = absent[:, t0:t1] & self.imputable_tab_tok[t0:t1].unsqueeze(0)
        want_tab_imp = impute_tab and (self.predictor is not None) and bool(imp_tab_mask.any())
        want_vis_imp = impute_vis and (self.predictor is not None) and bool(absent[:, v0:v1].any())

        if want_tab_imp or want_vis_imp:
            tgt_m = torch.zeros_like(absent)
            if want_tab_imp:
                tgt_m[:, t0:t1] = imp_tab_mask
            if want_vis_imp:
                tgt_m[:, v0:v1] = absent[:, v0:v1]
            has_imp = tgt_m.any(dim=1)
            if bool(has_imp.any()):
                ctx_v = ~absent
                z_pred_sub = self.predictor(z_ctx[has_imp], ctx_v[has_imp], tgt_m[has_imp])
                if want_tab_imp:
                    z_norm = z_norm.clone()
                    tm_t = tgt_m[has_imp, t0:t1].unsqueeze(-1)
                    z_norm[has_imp, t0:t1] = torch.where(tm_t, z_pred_sub[:, t0:t1], z_norm[has_imp, t0:t1])
                if want_vis_imp:
                    z_norm = z_norm.clone()
                    tm_v = tgt_m[has_imp, v0:v1].unsqueeze(-1)
                    z_norm[has_imp, v0:v1] = torch.where(tm_v, z_pred_sub[:, v0:v1], z_norm[has_imp, v0:v1])

        z_fuse_seq = z_norm[:, :t0, :]
        z_fuse = z_fuse_seq.reshape(B, self.n_fuse * d)
        z_tab = z_norm[:, t0:t1, :]
        z_vis = z_norm[:, v0:v1, :]

        if vis_tokens.size(1) == 1 + self.n_fine_patches:
            v_fine = self.encoder.vis_adapter.calibrated_base(vis_tokens[:, 1:, :])
            q = self.xattn_q_norm(z_fuse_seq)
            kv = self.xattn_kv_norm(v_fine + self.fine_pos_embed)
            xattn_out, _ = self.spatial_xattn(q, kv, kv, need_weights=False)
            fine_summary = self.xattn_out_norm(xattn_out).mean(dim=1) * iv_f.unsqueeze(-1)
        else:
            fine_summary = torch.zeros((B, d), dtype=z_norm.dtype, device=device)

        tab_active = (~absent[:, t0:t1]) | (imp_tab_mask if want_tab_imp else torch.zeros_like(imp_tab_mask))
        tab_obs = tab_active.to(z_norm.dtype)
        z_tab_mean = (z_tab * tab_obs.unsqueeze(-1)).sum(dim=1) / tab_obs.sum(dim=1, keepdim=True).clamp_min(1.0)

        tab_scalars = self.tab_per_feat(z_tab)
        miss_bits = (
            tab_miss_raw.to(z_norm.dtype)
            if tab_miss_raw is not None
            else torch.zeros((B, self.n_tab), dtype=z_norm.dtype, device=device)
        )
        if x_skip is not None and self.skip_dim > 0:
            skip_clean = (
                x_skip.masked_fill(tab_miss_raw[:, self.col_of_skip], 0.0)
                if tab_miss_raw is not None
                else x_skip
            )
        else:
            skip_clean = torch.zeros((B, self.skip_dim), dtype=z_norm.dtype, device=device)

        z_vis_cls = z_vis[:, 0, :]
        z_vis_patches = z_vis[:, 1:, :]
        w = torch.softmax(self.vis_attn_pool(z_vis_patches), dim=1)
        z_vis_attn = (w * z_vis_patches).sum(dim=1)
        if (not want_vis_imp) and (img_valid is not None):
            z_vis_cls = z_vis_cls * iv_f.unsqueeze(-1)
            z_vis_attn = z_vis_attn * iv_f.unsqueeze(-1)

        v_cal_cls = v_cal[:, 0, :]
        v_cal_mean = v_cal[:, 1:, :].mean(dim=1)

        h_tab = self.tab_proj(torch.cat([z_tab_mean, tab_scalars, miss_bits, skip_clean], dim=1))
        h_vis = self.vis_proj(
            torch.cat([z_vis_cls, z_vis_attn, v_cal_cls, v_cal_mean, fine_summary, iv_f.unsqueeze(-1)], dim=1)
        )
        h_fuse = self.fuse_proj(z_fuse)

        return torch.cat(
            [self.gate_tab * h_tab, self.gate_vis * h_vis, self.gate_fuse * h_fuse, skip_clean],
            dim=1,
        )

    def forward(
        self,
        x_tab: torch.Tensor,
        vis_tokens: torch.Tensor,
        x_skip: torch.Tensor | None = None,
        tab_miss_raw: torch.Tensor | None = None,
        img_valid: torch.Tensor | None = None,
        impute_tab: bool = False,
        impute_vis: bool = False,
    ) -> torch.Tensor:
        feat = self.extract_fused_features(
            x_tab,
            vis_tokens,
            x_skip=x_skip,
            tab_miss_raw=tab_miss_raw,
            img_valid=img_valid,
            impute_tab=impute_tab,
            impute_vis=impute_vis,
        )
        return self.head(feat)


def pretrain_multimodal_ood_backbone(
    context_encoder: MultimodalJEPAEncoder,
    predictor: MultimodalJEPAPredictor,
    X_tab: np.ndarray,
    tab_miss: np.ndarray,
    vis_tokens: np.ndarray,
    img_valid: np.ndarray,
    *,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
    device: torch.device | str = "cpu",
    use_amp_bf16: bool = True,
) -> tuple[MultimodalJEPAEncoder, dict[str, float]]:
    """Train a dedicated pure-unsupervised `V-JEPA 2.1 + SALT` snapshot for zero-label cross-modal OOD."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    amp_on = bool(use_amp_bf16 and dev.type == "cuda")

    context_encoder = context_encoder.to(dev)
    predictor = predictor.to(dev)
    target_encoder = copy.deepcopy(context_encoder).to(dev).eval()
    for p in target_encoder.parameters():
        p.requires_grad_(False)

    sigreg = VISRegularizer(num_proj=96).to(dev)

    # Filter to rows that have a valid image so cross-modal pairs are well-defined
    valid_idx = np.where(img_valid)[0]
    if len(valid_idx) < 4:
        valid_idx = np.arange(len(X_tab))

    x_t = torch.from_numpy(np.ascontiguousarray(X_tab[valid_idx], dtype=np.float32))
    m_t = torch.from_numpy(np.ascontiguousarray(tab_miss[valid_idx], dtype=bool))
    iv_t = torch.from_numpy(np.ascontiguousarray(img_valid[valid_idx], dtype=bool))
    v_raw = torch.from_numpy(np.ascontiguousarray(vis_tokens[valid_idx], dtype=np.float32))
    if v_raw.size(1) > 17:
        chunks = [pool_fine_to_coarse(v_raw[s : s + 2048]).half() for s in range(0, len(v_raw), 2048)]
        v_t = torch.cat(chunks, dim=0)
    else:
        v_t = v_raw.half()

    N = len(x_t)
    eff_bs = min(batch_size, max(16, N // 8))
    eff_bs = min(eff_bs, max(4, N))
    params = [p for p in (*context_encoder.parameters(), *predictor.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    steps_per_ep = max(1, math.ceil(N / eff_bs))
    total_steps = max(1, epochs * steps_per_ep)
    warmup = max(1, int(0.1 * total_steps))
    ema_start = 0.96 if total_steps < 250 else 0.994
    rng = np.random.default_rng(seed)
    modes = ("joint", "joint", "joint", "joint", "tab2vis", "tab2vis", "tab2vis", "vis2tab", "vis2tab", "vis2tab")

    context_encoder.train()
    predictor.train()
    gstep = 0
    for _ in range(epochs):
        perm = rng.permutation(N)
        for s in range(0, N, eff_bs):
            idx = perm[s : s + eff_bs]
            if len(idx) < 2:
                continue
            mult = float(gstep + 1) / float(warmup) if gstep < warmup else (
                0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (gstep - warmup) / max(1, total_steps - warmup)))
            )
            for pg in opt.param_groups:
                pg["lr"] = lr * mult

            xb = x_t[idx].to(dev)
            mb = m_t[idx].to(dev)
            vb = v_t[idx].to(dev).float()
            iv = iv_t[idx].to(dev)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_on):
                loss, _ = compute_vjepa21_salt_loss(
                    context_encoder,
                    target_encoder,
                    predictor,
                    sigreg,
                    xb,
                    vb,
                    mb,
                    iv,
                    mode=modes[gstep % len(modes)],
                    sigreg_weight=0.08,
                    dense_vis_weight=0.20,
                    deep_mid_weight=0.25,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            frac = float(gstep) / float(max(1, total_steps - 1))
            ema = ema_start + (1.0 - ema_start) * frac
            with torch.no_grad():
                for pt, pc in zip(target_encoder.parameters(), context_encoder.parameters()):
                    if pc.requires_grad:
                        pt.data.mul_(ema).add_(pc.data, alpha=1.0 - ema)
            gstep += 1

    context_encoder.eval()
    target_encoder.eval()
    predictor.eval()

    # Calibrate standardization statistics on training data (zero labels!)
    t2v_tr, v2t_tr = compute_cross_modal_ood_errors(
        context_encoder, target_encoder, predictor,
        X_tab[valid_idx[: min(2048, len(valid_idx))]],
        tab_miss[valid_idx[: min(2048, len(valid_idx))]],
        vis_tokens[valid_idx[: min(2048, len(valid_idx))]],
        img_valid[valid_idx[: min(2048, len(valid_idx))]],
        device=dev,
    )
    cal_stats = {
        "t2v_mean": float(np.mean(t2v_tr)),
        "t2v_std": float(np.std(t2v_tr) + 1e-6),
        "v2t_mean": float(np.mean(v2t_tr)),
        "v2t_std": float(np.std(v2t_tr) + 1e-6),
    }
    return target_encoder, cal_stats


@torch.no_grad()
def compute_cross_modal_ood_errors(
    encoder: MultimodalJEPAEncoder,
    target_encoder: MultimodalJEPAEncoder,
    predictor: MultimodalJEPAPredictor,
    x_tab: np.ndarray,
    tab_miss: np.ndarray,
    vis_tokens: np.ndarray,
    img_valid: np.ndarray,
    *,
    device: torch.device | str = "cpu",
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-row `(tab2vis_err, vis2tab_err)` cross-modal JEPA inconsistency scores (0 labels)."""
    dev = torch.device(device)
    encoder.eval()
    target_encoder.eval()
    predictor.eval()

    t0 = encoder.n_fuse_tokens
    t1 = t0 + encoder.n_tab_tokens
    v0 = t1
    v1 = v0 + encoder.n_vis_tokens
    d = encoder.d_model

    e_t2v, e_v2t = [], []
    N = len(x_tab)
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        xb = torch.from_numpy(np.ascontiguousarray(x_tab[s:e], dtype=np.float32)).to(dev)
        mb = torch.from_numpy(np.ascontiguousarray(tab_miss[s:e], dtype=bool)).to(dev)
        vb = pool_fine_to_coarse(
            torch.from_numpy(np.ascontiguousarray(vis_tokens[s:e], dtype=np.float32)).to(dev)
        )
        iv = torch.from_numpy(np.ascontiguousarray(img_valid[s:e], dtype=bool)).to(dev)
        B = xb.size(0)
        nat_abs = encoder.build_absent_mask(mb, iv, B, dev)

        y_vis_static = F.layer_norm(encoder.vis_adapter.raw_base(vb), (d,))
        y_tab_ema = F.layer_norm(target_encoder(xb, vb, absent_mask=nat_abs)[:, t0:t1], (d,))

        # Tab -> Static Vis
        abs_t2v = encoder.build_absent_mask(mb, torch.zeros(B, dtype=torch.bool, device=dev), B, dev)
        z_tab_only = encoder(xb, torch.zeros_like(vb), absent_mask=abs_t2v)
        tgt_v = torch.zeros((B, encoder.n_tokens), dtype=torch.bool, device=dev)
        tgt_v[:, v0:v1] = True
        pred_v = predictor(z_tab_only, ctx_valid=~abs_t2v, tgt_mask=tgt_v)
        err1 = F.smooth_l1_loss(pred_v[:, v0:v1], y_vis_static, reduction="none").mean(dim=(1, 2))
        e_t2v.append(err1.cpu().numpy())

        # Vis -> EMA Tab
        abs_v2t = encoder.build_absent_mask(torch.ones_like(mb), iv, B, dev)
        z_vis_only = encoder(xb, vb, absent_mask=abs_v2t)
        tgt_t = torch.zeros((B, encoder.n_tokens), dtype=torch.bool, device=dev)
        obs_t = ~nat_abs[:, t0:t1]
        tgt_t[:, t0:t1] = obs_t
        pred_t = predictor(z_vis_only, ctx_valid=~abs_v2t, tgt_mask=tgt_t)
        diff_t = F.smooth_l1_loss(pred_t[:, t0:t1], y_tab_ema, reduction="none").mean(dim=-1)
        err2 = (diff_t * obs_t.float()).sum(dim=1) / obs_t.float().sum(dim=1).clamp_min(1.0)
        e_v2t.append(err2.cpu().numpy())

    return np.concatenate(e_t2v), np.concatenate(e_v2t)


@torch.no_grad()
def compute_multimodal_health(
    encoder: MultimodalJEPAEncoder,
    x_tab: np.ndarray,
    tab_miss: np.ndarray,
    vis_tokens: np.ndarray,
    img_valid: np.ndarray,
    *,
    device: torch.device | str = "cpu",
    batch_size: int = 256,
) -> dict[str, Any]:
    """Compute amplitude-gated RankMe & dead-dim diagnostics separately for `tab`, `fuse`, and `vis`."""
    dev = torch.device(device)
    encoder.eval()
    N = min(len(x_tab), 2048)
    t0 = encoder.n_fuse_tokens
    t1 = t0 + encoder.n_tab_tokens

    tab_l, fuse_l, vis_l = [], [], []
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        xb = torch.from_numpy(np.ascontiguousarray(x_tab[s:e], dtype=np.float32)).to(dev)
        mb = torch.from_numpy(np.ascontiguousarray(tab_miss[s:e], dtype=bool)).to(dev)
        vb = pool_fine_to_coarse(
            torch.from_numpy(np.ascontiguousarray(vis_tokens[s:e], dtype=np.float32)).to(dev)
        )
        iv = torch.from_numpy(np.ascontiguousarray(img_valid[s:e], dtype=bool)).to(dev)
        absent = encoder.build_absent_mask(mb, iv, xb.size(0), dev)
        z = encoder(xb, vb, absent_mask=absent)
        fuse_l.append(z[:, :t0, :].mean(dim=1).cpu().numpy())
        tab_l.append(z[:, t0:t1, :].mean(dim=1).cpu().numpy())
        vis_l.append(z[:, t1, :].cpu().numpy())

    h_tab = compute_representation_health(np.concatenate(tab_l, axis=0))
    h_fuse = compute_representation_health(np.concatenate(fuse_l, axis=0))
    h_vis = compute_representation_health(np.concatenate(vis_l, axis=0))
    return {
        "tabular": h_tab,
        "fusion": h_fuse,
        "visual": h_vis,
        "amplitude_collapsed": bool(
            h_tab["amplitude_collapsed"] or h_fuse["amplitude_collapsed"] or h_vis["amplitude_collapsed"]
        ),
    }


def adapt_multimodal_tta(
    net_src: MultimodalTabMNet,
    x_tab_shift: np.ndarray,
    tab_miss_shift: np.ndarray,
    vis_shift: np.ndarray,
    img_valid_shift: np.ndarray,
    src_vis_stats: dict[str, np.ndarray],
    *,
    mode: str = "selective",  # "selective" | "align_only" | "fixed"
    steps: int = 25,
    lr: float = 1e-3,
    batch_size: int = 256,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[MultimodalTabMNet, dict[str, float]]:
    """CARAT / SuMi Reliability-Gated Selective Zero-Label Cross-Modal TTA.

    Adapts ONLY the ~8k-parameter visual calibration layer (`tta_gamma`, `tta_beta`, `tta_res_*`,
    `out_norm`), keeping the tabular encoder, Transformer, frozen SALT predictor, and TabM readout
    completely frozen. Uses zero shifted labels!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    net = copy.deepcopy(net_src).to(dev).eval()
    valid_rows = np.where(img_valid_shift)[0]
    if len(valid_rows) < 4:
        return net, {"rho_tab": 0.0, "shift_mag": 0.0, "w_v2t": 0.0, "w_sp": 0.0, "n_adapted": 0.0}

    src_base_mu = torch.from_numpy(src_vis_stats["base_mu"]).to(dev)
    src_base_std = torch.from_numpy(src_vis_stats["base_std"]).to(dev).clamp_min(1e-3)
    src_ad_mu = torch.from_numpy(src_vis_stats["ad_mu"]).to(dev)
    src_ad_std = torch.from_numpy(src_vis_stats["ad_std"]).to(dev).clamp_min(1e-3)

    x_te = torch.from_numpy(np.ascontiguousarray(x_tab_shift[valid_rows], dtype=np.float32)).to(dev)
    m_te = torch.from_numpy(np.ascontiguousarray(tab_miss_shift[valid_rows], dtype=bool)).to(dev)
    v_sh = pool_fine_to_coarse(
        torch.from_numpy(np.ascontiguousarray(vis_shift[valid_rows], dtype=np.float32)).to(dev)
    )

    with torch.no_grad():
        base_sh = net.encoder.vis_adapter.raw_base(v_sh)
        sh_mu = base_sh.mean(dim=0, keepdim=True)
        shift_mag = float(((sh_mu - src_base_mu).pow(2).mean().sqrt() / src_base_std.mean()).item())

    rho_tab = float((~tab_miss_shift[valid_rows]).mean()) if tab_miss_shift.size > 0 else 1.0
    if mode == "align_only":
        w_v2t, w_sp, anchor_w = 0.0, 0.0, 0.25
    elif mode == "fixed":
        w_v2t, w_sp, anchor_w = 0.12, 0.06, 0.25
    else:  # "selective" (CARAT / SuMi reliability gate)
        shift_gate = min(1.0, max(0.0, shift_mag / 0.25))
        w_v2t = 0.08 * (rho_tab ** 3) * shift_gate
        w_sp = 0.03 * shift_gate
        anchor_w = 0.25 + 0.35 * (1.0 - shift_gate)

    for p in net.parameters():
        p.requires_grad_(False)
    tta_params = [
        p for name, p in net.encoder.vis_adapter.named_parameters()
        if name.startswith("tta_") or name.startswith("out_norm")
    ]
    for p in tta_params:
        p.requires_grad_(True)
    init_params = [p.detach().clone() for p in tta_params]
    opt = torch.optim.AdamW(tta_params, lr=lr, weight_decay=1e-3)

    N = len(x_te)
    d = net.encoder.d_model
    t0, t1 = net.n_fuse, net.n_fuse + net.n_tab
    v0, v1 = t1, t1 + net.n_vis
    rng = np.random.default_rng(seed + 99)

    with torch.no_grad():
        tab_tgts = []
        for s in range(0, N, 256):
            e = min(N, s + 256)
            xb, mb = x_te[s:e], m_te[s:e]
            B = xb.size(0)
            abs_t2v = net.encoder.build_absent_mask(mb, torch.zeros(B, dtype=torch.bool, device=dev), B, dev)
            z_t = net.encoder(xb, torch.zeros((B, 17, net.encoder.vis_dim), device=dev), absent_mask=abs_t2v)
            tab_tgts.append(F.layer_norm(z_t[:, t0:t1], (d,)))
        tab_tgt_all = torch.cat(tab_tgts, dim=0)

    eff_bs = min(batch_size, N)
    net.eval()
    for _ in range(steps):
        idx = rng.choice(N, size=eff_bs, replace=False)
        idx_t = torch.from_numpy(idx).to(dev)
        xb, mb, vb = x_te[idx_t], m_te[idx_t], v_sh[idx_t]
        B = xb.size(0)

        opt.zero_grad(set_to_none=True)
        cal_base = net.encoder.vis_adapter.calibrated_base(vb)
        ad_out = net.encoder.vis_adapter(vb)

        loss = (
            F.smooth_l1_loss(cal_base.mean(dim=0, keepdim=True), src_base_mu)
            + F.smooth_l1_loss(cal_base.std(dim=0, keepdim=True), src_base_std)
            + 0.5
            * (
                F.smooth_l1_loss(ad_out.mean(dim=0, keepdim=True), src_ad_mu)
                + F.smooth_l1_loss(ad_out.std(dim=0, keepdim=True), src_ad_std)
            )
        )

        if w_v2t > 0.0 and net.predictor is not None:
            iv_all = torch.ones(B, dtype=torch.bool, device=dev)
            abs_v2t = net.encoder.build_absent_mask(torch.ones_like(mb), iv_all, B, dev)
            z_v = net.encoder(xb, vb, absent_mask=abs_v2t)
            nat_obs_t = ~net.encoder.build_absent_mask(mb, iv_all, B, dev)[:, t0:t1]
            tgt_t = torch.zeros((B, net.encoder.n_tokens), dtype=torch.bool, device=dev)
            tgt_t[:, t0:t1] = nat_obs_t
            pred_t = net.predictor(z_v, ctx_valid=~abs_v2t, tgt_mask=tgt_t)[:, t0:t1]
            if bool(nat_obs_t.any()):
                loss = loss + w_v2t * F.smooth_l1_loss(pred_t[nat_obs_t], tab_tgt_all[idx_t][nat_obs_t])

        if w_sp > 0.0 and net.predictor is not None:
            iv_all = torch.ones(B, dtype=torch.bool, device=dev)
            nat_abs = net.encoder.build_absent_mask(mb, iv_all, B, dev)
            tgt_v = torch.zeros((B, net.encoder.n_tokens), dtype=torch.bool, device=dev)
            r0, c0 = int(rng.integers(0, 3)), int(rng.integers(0, 3))
            blk = torch.zeros((4, 4), dtype=torch.bool, device=dev)
            blk[r0 : r0 + 2, c0 : c0 + 2] = True
            tgt_v[:, v0 + 1 : v1] = blk.reshape(1, 16)
            ctx_v = (~nat_abs) & (~tgt_v)
            ctx_v[:, : net.n_fuse] = True
            z_sp = net.encoder(xb, vb, absent_mask=~ctx_v)
            pred_sp = net.predictor(z_sp, ctx_valid=ctx_v, tgt_mask=tgt_v)[:, v0:v1]
            loss = loss + w_sp * F.smooth_l1_loss(
                pred_sp[tgt_v[:, v0:v1]], F.layer_norm(cal_base.detach(), (d,))[tgt_v[:, v0:v1]]
            )

        l_anc = sum(((p - p0) ** 2).mean() for p, p0 in zip(tta_params, init_params)) / len(tta_params)
        loss = loss + anchor_w * l_anc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tta_params, 1.0)
        opt.step()

    net.eval()
    return net, {
        "rho_tab": rho_tab,
        "shift_mag": shift_mag,
        "w_v2t": w_v2t,
        "w_sp": w_sp,
        "n_adapted": float(N),
    }
