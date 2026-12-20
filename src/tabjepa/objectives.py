"""Modular JEPA pretraining objectives & mask samplers (Dec 2026 mechanisms).

Implements:
  - GPU-vectorized uniform & SphereShift difficulty-guided mask samplers covering
    ALL `D` feature tokens (`n_reg .. n_reg + D - 1`) while always keeping `[REG]`
    tokens in the context sequence.
  - `CAREHead` (`arXiv:2612.16728`): anti-feature-suppression via alignment-error difficulty.
  - `FixedTargetAnchorHead` (`arXiv:2612.26987` Thm 6-7): raw-value target anchor.
  - `ContextInfoBottleneckGate` (`arXiv:2612.26729`): strict-fp32 Gaussian-channel CIB gate.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_feature_masks_gpu(
    batch_size: int,
    n_features: int,
    min_ctx: int,
    max_ctx: int,
    min_trgt: int,
    max_trgt: int,
    num_preds: int,
    device: torch.device,
    rng: torch.Generator,
    n_reg_tokens: int = 1,
    diff_weights: torch.Tensor | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Sample disjoint context and target token indices over ALL `D` features.

    Token indices `0 .. n_reg_tokens - 1` (`[REG]`) are ALWAYS prepended to context.
    Feature token indices `n_reg_tokens .. n_reg_tokens + D - 1` are partitioned cleanly
    so every single column of the table participates in both context and target masking.
    """
    if n_features < 2:
        raise ValueError(f"TabJEPA requires at least 2 input features, got {n_features}")

    eff_min_ctx = max(1, min(min_ctx, n_features - 1))
    eff_max_ctx = max(eff_min_ctx, min(max_ctx, n_features - 1))
    eff_min_trgt = max(1, min(min_trgt, n_features - eff_min_ctx))
    eff_max_trgt = max(eff_min_trgt, min(max_trgt, n_features - eff_min_ctx))

    for _ in range(64):
        r_ctx = float(torch.rand(1, device=device, generator=rng).item())
        r_trgt = float(torch.rand(1, device=device, generator=rng).item())
        n_ctx = int(eff_min_ctx + round((eff_max_ctx - eff_min_ctx) * r_ctx))
        n_trgt = int(eff_min_trgt + round((eff_max_trgt - eff_min_trgt) * r_trgt))
        if n_ctx + n_trgt <= n_features and n_ctx > 0 and n_trgt > 0:
            break
    else:
        n_ctx = eff_min_ctx
        n_trgt = max(1, min(eff_min_trgt, n_features - n_ctx))

    if diff_weights is None:
        order = torch.argsort(
            torch.rand(batch_size, n_features, device=device, generator=rng), dim=1
        )
        ctx_feat = order[:, :n_ctx] + n_reg_tokens
        rem_feat = order[:, n_ctx:]
        rem_len = rem_feat.size(1)
        masks_pred: list[torch.Tensor] = []
        for _ in range(num_preds):
            sub = torch.argsort(
                torch.rand(batch_size, rem_len, device=device, generator=rng), dim=1
            )[:, :n_trgt]
            masks_pred.append((torch.gather(rem_feat, 1, sub) + n_reg_tokens).contiguous())
    else:
        log_w = torch.log(diff_weights.clamp_min(1e-6))  # [D]
        u_all = torch.rand(batch_size, n_features, device=device, generator=rng).clamp(
            1e-6, 1.0 - 1e-6
        )
        g_all = -torch.log(-torch.log(u_all))
        order = torch.argsort(g_all + log_w.unsqueeze(0), dim=1)
        ctx_feat = order[:, :n_ctx] + n_reg_tokens
        rem_feat = order[:, n_ctx:]
        rem_len = rem_feat.size(1)
        rem_log_w = log_w[rem_feat]
        masks_pred = []
        for _ in range(num_preds):
            u_sub = torch.rand(batch_size, rem_len, device=device, generator=rng).clamp(
                1e-6, 1.0 - 1e-6
            )
            g_sub = -torch.log(-torch.log(u_sub))
            sub_idx = torch.topk(g_sub + rem_log_w, k=n_trgt, dim=1).indices
            masks_pred.append((torch.gather(rem_feat, 1, sub_idx) + n_reg_tokens).contiguous())

    if n_reg_tokens > 0:
        reg_idx = (
            torch.arange(n_reg_tokens, device=device, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
        ctx_full = torch.cat([reg_idx, ctx_feat], dim=1).contiguous()
    else:
        ctx_full = ctx_feat.contiguous()

    return [ctx_full], masks_pred


class CAREHead(nn.Module):
    """Corrective Attribute Recovery via Error (arXiv:2612.16728, pretraining-only)."""

    def __init__(self, d_model: int, hidden_mult: int = 1) -> None:
        super().__init__()
        mid = max(32, d_model * hidden_mult)
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, mid),
            nn.GELU(),
            nn.Linear(mid, 1),
        )

    def forward(self, z_pred: torch.Tensor) -> torch.Tensor:
        return self.net(z_pred).squeeze(-1)


class FixedTargetAnchorHead(nn.Module):
    """Fixed-target value readout (arXiv:2612.26987 Thm 6-7, pretraining-only)."""

    def __init__(
        self,
        d_model: int,
        num_indices: list[int],
        cardinalities: list[tuple[int, int]],
        n_reg_tokens: int = 1,
    ) -> None:
        super().__init__()
        n_tokens = n_reg_tokens + len(num_indices) + len(cardinalities)
        tok_is_num = [False] * n_tokens
        tok_to_raw = [-1] * n_tokens
        tok_to_cat = [-1] * n_tokens

        num_end = n_reg_tokens + len(num_indices)
        for pos in range(n_reg_tokens, n_tokens):
            if pos < num_end:
                tok_is_num[pos] = True
                tok_to_raw[pos] = int(num_indices[pos - n_reg_tokens])
            else:
                ci = pos - num_end
                tok_to_raw[pos] = int(cardinalities[ci][0])
                tok_to_cat[pos] = ci

        self.tok_to_raw = tok_to_raw
        self.tok_to_cat = tok_to_cat
        self.num_weight = nn.Parameter(torch.empty(n_tokens, d_model))
        self.num_bias = nn.Parameter(torch.zeros(n_tokens))
        nn.init.kaiming_uniform_(self.num_weight, a=math.sqrt(5))

        self.cat_heads = nn.ModuleList([nn.Linear(d_model, card[1]) for card in cardinalities])
        self.cat_log_norm = [1.0 / max(math.log(card[1]), 1.0) for card in cardinalities]

        self.register_buffer("_tok_is_num", torch.tensor(tok_is_num, dtype=torch.bool))
        self.register_buffer("_tok_to_raw", torch.tensor(tok_to_raw, dtype=torch.long))

    def compute_loss(
        self,
        z_pred_hid: torch.Tensor,
        masks_pred: list[torch.Tensor],
        batch_raw: torch.Tensor,
    ) -> torch.Tensor:
        m_all = torch.cat(masks_pred, dim=0)
        b_rep = batch_raw.repeat(len(masks_pred), 1)
        z_f = z_pred_hid.float()
        losses: list[torch.Tensor] = []

        is_num = self._tok_is_num[m_all]
        if is_num.any():
            pred_val = (z_f * self.num_weight[m_all]).sum(dim=-1) + self.num_bias[m_all]
            raw_cols = self._tok_to_raw[m_all].clamp_min(0)
            true_val = torch.gather(b_rep, 1, raw_cols)
            losses.append(F.smooth_l1_loss(pred_val[is_num], true_val[is_num], beta=0.1))

        if len(self.cat_heads) > 0:
            cat_terms = []
            for pos, ci in enumerate(self.tok_to_cat):
                if ci < 0:
                    continue
                sel = m_all == pos
                if not sel.any():
                    continue
                logits = self.cat_heads[ci](z_f[sel])
                raw_col = self.tok_to_raw[pos]
                targets = b_rep[:, raw_col].unsqueeze(1).expand_as(m_all)[sel].long()
                cat_terms.append(F.cross_entropy(logits, targets) * self.cat_log_norm[ci])
            if cat_terms:
                losses.append(sum(cat_terms) / len(cat_terms))

        if not losses:
            return torch.zeros((), device=z_pred_hid.device, dtype=torch.float32)
        return sum(losses) / len(losses)


class ContextInfoBottleneckGate(nn.Module):
    """Tabular CIB-JEPA (arXiv:2612.26729): strict-fp32 Gaussian-channel context gate."""

    def __init__(
        self,
        d_model: int,
        init_bias: float = 1.1,
        temp: float = 1.0,
        target_rate: float = 0.75,
    ) -> None:
        super().__init__()
        self.temp = float(temp)
        self.target_rate = float(target_rate)
        self.gate_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, max(16, d_model // 4)),
            nn.GELU(),
            nn.Linear(max(16, d_model // 4), 1),
        )
        nn.init.zeros_(self.gate_proj[-1].weight)
        nn.init.constant_(self.gate_proj[-1].bias, init_bias)

    def forward(
        self, tok_emb: torch.Tensor, training: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_dtype = tok_emb.dtype
        with torch.autocast(device_type=tok_emb.device.type, enabled=False):
            tok_f = tok_emb.float()
            logits = self.gate_proj(tok_f)
            g_f = torch.sigmoid(logits / self.temp).clamp(1e-4, 1.0 - 1e-4)
            if training:
                sigma = tok_f.detach().std(dim=-1, keepdim=True).clamp_min(1e-3)
                noise = torch.randn_like(tok_f) * sigma
                noise_scale = torch.sqrt((1.0 - g_f.square()).clamp_min(1e-5))
                out_f = g_f * tok_f + noise_scale * noise
            else:
                out_f = g_f * tok_f
            g_bar = g_f.mean().clamp(1e-4, 1.0 - 1e-4)
            p0 = self.target_rate
            kl_budget = g_bar * torch.log(g_bar / p0) + (1.0 - g_bar) * torch.log(
                (1.0 - g_bar) / (1.0 - p0)
            )
            ent = -(g_f * torch.log(g_f) + (1.0 - g_f) * torch.log(1.0 - g_f)).mean()
            rate_loss = kl_budget + 0.05 * ent
        return out_f.to(orig_dtype), g_f.squeeze(-1), rate_loss
