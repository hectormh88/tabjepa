"""Clean-room PyTorch tabular JEPA architecture (Encoder, Predictor, TabM, HL-Gauss, Readout heads).

Design highlights:
  - 100% GPU-native tokenization supporting Linear, Tail-Aware Piecewise Linear (`PLE`),
    and Periodic Fourier (`PLR`) numerical embeddings alongside matched categorical embeddings.
  - Returns post-transformer `H` cleanly via `return_h=True` for SADL (no fragile hooks).
  - Predictor positional embeddings span ALL `T = n_reg_tokens + D` tokens so every
    single feature column (`1..D`) participates in masked pretraining, OOD detection,
    and missing-value latent imputation (fixing the upstream last-column blind spot).
  - Optional `VarTJEPAPredictor` (ICML 2026) predicting `(mu, logvar)` for variational pretraining.
  - Parameter-efficient `TabM` BatchEnsemble multi-head readout (`k` sub-models, ICLR 2025)
    with native epistemic uncertainty and `HL-Gauss` distributional regression (`predict_quantiles`).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def gather_tokens(x: torch.Tensor, masks: list[torch.Tensor]) -> torch.Tensor:
    """Gather token subsets `[B, K, d]` for each index tensor `[B, K]` in `masks`."""
    out = []
    d = x.size(-1)
    for m in masks:
        idx = m.unsqueeze(-1).expand(-1, -1, d)
        out.append(torch.gather(x, dim=1, index=idx))
    return torch.cat(out, dim=0)


def init_jepa_weights(module: nn.Module) -> None:
    """Truncated-normal weight initialization matching T-JEPA / I-JEPA (preserves tokenizer embeddings)."""
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        if module.bias is not None:
            nn.init.zeros_(module.bias)
        if module.weight is not None:
            nn.init.ones_(module.weight)


def build_1d_sincos_pos_embed(n_tokens: int, d_model: int) -> torch.Tensor:
    """Deterministic unit-scale 1D sinusoidal positional embeddings `[1, n_tokens, d_model]`."""
    pos = torch.arange(n_tokens, dtype=torch.float32)
    half = d_model // 2
    omega = torch.arange(half, dtype=torch.float32) / max(1.0, float(half))
    omega = 1.0 / (10000.0 ** omega)
    angles = pos[:, None] * omega[None, :]
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
    if emb.size(1) < d_model:
        emb = torch.cat([emb, torch.zeros(n_tokens, d_model - emb.size(1))], dim=1)
    return emb.unsqueeze(0)


class SinusoidalPositionalEncoding(nn.Module):
    """Deterministic sinusoidal column positional encoding."""

    def __init__(self, d_model: int, max_len: int = 4096) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(100.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            cos_term = torch.cos(position * div_term)
            pe[:, 1::2] = cos_term[:, : d_model // 2]
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1), :].to(dtype=x.dtype, device=x.device).unsqueeze(0)


class TabularTokenizer(nn.Module):
    """Linear numerical + categorical tokenizer mapping `[B, D]` -> `[B, n_reg + D, d_model]`."""

    def __init__(
        self,
        num_indices: list[int],
        cardinalities: list[tuple[int, int]],
        d_model: int,
        n_reg_tokens: int = 1,
    ) -> None:
        super().__init__()
        self.num_indices = list(num_indices)
        self.cat_indices = [int(c[0]) for c in cardinalities]
        self.cat_cards = [int(c[1]) for c in cardinalities]
        self.d_model = int(d_model)
        self.n_reg_tokens = int(n_reg_tokens)

        n_num = len(self.num_indices)
        self.num_weight = nn.Parameter(torch.empty(n_reg_tokens + n_num, d_model))
        self.num_bias = nn.Parameter(torch.empty(n_num, d_model)) if n_num > 0 else None
        nn.init.kaiming_uniform_(self.num_weight, a=math.sqrt(5))
        if self.num_bias is not None:
            nn.init.kaiming_uniform_(self.num_bias, a=math.sqrt(5))

        if self.cat_cards:
            self.cat_embeddings = nn.ModuleList(
                [nn.Embedding(card, d_model) for card in self.cat_cards]
            )
            for emb in self.cat_embeddings:
                nn.init.kaiming_uniform_(emb.weight, a=math.sqrt(5))
            self.cat_bias = nn.Parameter(torch.empty(len(self.cat_cards), d_model))
            nn.init.kaiming_uniform_(self.cat_bias, a=math.sqrt(5))
        else:
            self.cat_embeddings = None
            self.cat_bias = None

        self.register_buffer(
            "_num_idx_t", torch.tensor(self.num_indices, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "_cat_idx_t", torch.tensor(self.cat_indices, dtype=torch.long), persistent=False
        )

    @property
    def n_tokens(self) -> int:
        return self.n_reg_tokens + len(self.num_indices) + len(self.cat_indices)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        device = x.device
        dtype = x.dtype

        reg_ones = torch.ones(B, self.n_reg_tokens, device=device, dtype=dtype)
        if len(self.num_indices) > 0:
            x_num = x.index_select(1, self._num_idx_t)
            x_num_full = torch.cat([reg_ones, x_num], dim=1)
        else:
            x_num_full = reg_ones

        tok = self.num_weight.unsqueeze(0) * x_num_full.unsqueeze(-1)
        if self.num_bias is not None:
            zero_reg = torch.zeros(
                self.n_reg_tokens, self.d_model, device=device, dtype=tok.dtype
            )
            tok = tok + torch.cat([zero_reg, self.num_bias], dim=0).unsqueeze(0)

        if self.cat_embeddings is not None and self.cat_bias is not None:
            x_cat = x.index_select(1, self._cat_idx_t).long()
            cat_toks = [
                emb(x_cat[:, i].clamp(0, card - 1))
                for i, (emb, card) in enumerate(zip(self.cat_embeddings, self.cat_cards))
            ]
            cat_stack = torch.stack(cat_toks, dim=1) + self.cat_bias.unsqueeze(0)
            tok = torch.cat([tok, cat_stack], dim=1)

        return tok


class PLEEncoderModule(nn.Module):
    """GPU-native Piecewise Linear Encoding `[B, n_num]` -> `[B, n_num, n_bins]`.

    Interior bins stay strictly in `[0, 1]`; outer boundaries (`bin 0` below `min` and
    last active bin above `max`) extrapolate smoothly via `log1p` so out-of-range covariate
    shifts remain visible to `JEPA-Loc` OOD without linear extrapolation blow-up.
    """

    def __init__(
        self, bin_left: np.ndarray, bin_inv_width: np.ndarray, bin_mask: np.ndarray
    ) -> None:
        super().__init__()
        self.n_num = int(bin_left.shape[0])
        self.n_bins = int(bin_left.shape[1])
        first_m = np.zeros_like(bin_mask, dtype=np.float32)
        last_m = np.zeros_like(bin_mask, dtype=np.float32)
        for j in range(self.n_num):
            active = int(round(float(bin_mask[j].sum())))
            if active > 0:
                first_m[j, 0] = 1.0
                last_m[j, active - 1] = 1.0
        self.register_buffer("bin_left", torch.from_numpy(np.ascontiguousarray(bin_left, dtype=np.float32)))
        self.register_buffer(
            "bin_inv_width", torch.from_numpy(np.ascontiguousarray(bin_inv_width, dtype=np.float32))
        )
        self.register_buffer("bin_mask", torch.from_numpy(np.ascontiguousarray(bin_mask, dtype=np.float32)))
        self.register_buffer("first_bin_mask", torch.from_numpy(first_m))
        self.register_buffer("last_bin_mask", torch.from_numpy(last_m))

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        z = (x_num.unsqueeze(-1) - self.bin_left.unsqueeze(0)) * self.bin_inv_width.unsqueeze(0)
        base = z.clamp(0.0, 1.0)
        left_ext = -torch.log1p((-z).clamp_min(0.0)) * self.first_bin_mask.unsqueeze(0)
        right_ext = torch.log1p((z - 1.0).clamp_min(0.0)) * self.last_bin_mask.unsqueeze(0)
        return (base + left_ext + right_ext) * self.bin_mask.unsqueeze(0)


class PLETabularTokenizer(nn.Module):
    """Tail-Aware Piecewise Linear numerical tokenizer (Gorishniy et al., NeurIPS 2022 / TabM)."""

    def __init__(
        self,
        num_indices: list[int],
        cardinalities: list[tuple[int, int]],
        d_model: int,
        n_reg_tokens: int,
        bin_left: np.ndarray,
        bin_inv_width: np.ndarray,
        bin_mask: np.ndarray,
    ) -> None:
        super().__init__()
        self.num_indices = list(num_indices)
        self.cat_indices = [int(c[0]) for c in cardinalities]
        self.cat_cards = [int(c[1]) for c in cardinalities]
        self.d_model = int(d_model)
        self.n_reg_tokens = int(n_reg_tokens)

        self.reg_tokens = nn.Parameter(torch.empty(n_reg_tokens, d_model))
        nn.init.kaiming_uniform_(self.reg_tokens, a=math.sqrt(5))

        n_num = len(self.num_indices)
        if n_num > 0:
            self.ple = PLEEncoderModule(bin_left, bin_inv_width, bin_mask)
            n_bins = self.ple.n_bins
            self.ple_weight = nn.Parameter(torch.empty(n_num, n_bins, d_model))
            self.ple_bias = nn.Parameter(torch.empty(n_num, d_model))
            for j in range(n_num):
                fan_in = max(1.0, float(bin_mask[j].sum()))
                bound = 1.0 / math.sqrt(fan_in)
                nn.init.uniform_(self.ple_weight[j], -bound, bound)
                nn.init.uniform_(self.ple_bias[j], -bound, bound)
        else:
            self.ple = None
            self.ple_weight = None
            self.ple_bias = None

        if self.cat_cards:
            self.cat_embeddings = nn.ModuleList(
                [nn.Embedding(card, d_model) for card in self.cat_cards]
            )
            for emb in self.cat_embeddings:
                nn.init.kaiming_uniform_(emb.weight, a=math.sqrt(5))
            self.cat_bias = nn.Parameter(torch.empty(len(self.cat_cards), d_model))
            nn.init.kaiming_uniform_(self.cat_bias, a=math.sqrt(5))
        else:
            self.cat_embeddings = None
            self.cat_bias = None

        self.register_buffer(
            "_num_idx_t", torch.tensor(self.num_indices, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "_cat_idx_t", torch.tensor(self.cat_indices, dtype=torch.long), persistent=False
        )

    @property
    def n_tokens(self) -> int:
        return self.n_reg_tokens + len(self.num_indices) + len(self.cat_indices)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        parts: list[torch.Tensor] = [
            self.reg_tokens.unsqueeze(0).expand(B, -1, -1).to(dtype=x.dtype)
        ]
        if self.ple is not None and self.ple_weight is not None and self.ple_bias is not None:
            x_num = x.index_select(1, self._num_idx_t)
            ple_vec = self.ple(x_num)
            num_tok = (
                torch.einsum("bni,nid->bnd", ple_vec, self.ple_weight) + self.ple_bias.unsqueeze(0)
            )
            parts.append(num_tok)

        if self.cat_embeddings is not None and self.cat_bias is not None:
            x_cat = x.index_select(1, self._cat_idx_t).long()
            cat_toks = [
                emb(x_cat[:, i].clamp(0, card - 1))
                for i, (emb, card) in enumerate(zip(self.cat_embeddings, self.cat_cards))
            ]
            cat_stack = torch.stack(cat_toks, dim=1) + self.cat_bias.unsqueeze(0)
            parts.append(cat_stack)

        return torch.cat(parts, dim=1)


class PLRTabularTokenizer(nn.Module):
    """Periodic Fourier numerical tokenizer (PLR, Gorishniy et al., NeurIPS 2022)."""

    def __init__(
        self,
        num_indices: list[int],
        cardinalities: list[tuple[int, int]],
        d_model: int,
        n_reg_tokens: int,
        n_frequencies: int = 16,
        freq_sigma: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_indices = list(num_indices)
        self.cat_indices = [int(c[0]) for c in cardinalities]
        self.cat_cards = [int(c[1]) for c in cardinalities]
        self.d_model = int(d_model)
        self.n_reg_tokens = int(n_reg_tokens)

        self.reg_tokens = nn.Parameter(torch.empty(n_reg_tokens, d_model))
        nn.init.kaiming_uniform_(self.reg_tokens, a=math.sqrt(5))

        n_num = len(self.num_indices)
        if n_num > 0:
            self.freqs = nn.Parameter(torch.randn(n_num, n_frequencies) * freq_sigma)
            in_p = 2 * n_frequencies + 1
            self.plr_weight = nn.Parameter(torch.empty(n_num, in_p, d_model))
            self.plr_bias = nn.Parameter(torch.empty(n_num, d_model))
            bound = 1.0 / math.sqrt(in_p)
            nn.init.uniform_(self.plr_weight, -bound, bound)
            nn.init.uniform_(self.plr_bias, -bound, bound)
        else:
            self.freqs = None
            self.plr_weight = None
            self.plr_bias = None

        if self.cat_cards:
            self.cat_embeddings = nn.ModuleList(
                [nn.Embedding(card, d_model) for card in self.cat_cards]
            )
            for emb in self.cat_embeddings:
                nn.init.kaiming_uniform_(emb.weight, a=math.sqrt(5))
            self.cat_bias = nn.Parameter(torch.empty(len(self.cat_cards), d_model))
            nn.init.kaiming_uniform_(self.cat_bias, a=math.sqrt(5))
        else:
            self.cat_embeddings = None
            self.cat_bias = None

        self.register_buffer(
            "_num_idx_t", torch.tensor(self.num_indices, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "_cat_idx_t", torch.tensor(self.cat_indices, dtype=torch.long), persistent=False
        )

    @property
    def n_tokens(self) -> int:
        return self.n_reg_tokens + len(self.num_indices) + len(self.cat_indices)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        parts: list[torch.Tensor] = [
            self.reg_tokens.unsqueeze(0).expand(B, -1, -1).to(dtype=x.dtype)
        ]
        if self.freqs is not None and self.plr_weight is not None and self.plr_bias is not None:
            x_num = x.index_select(1, self._num_idx_t)
            ang = 2.0 * math.pi * x_num.unsqueeze(-1) * self.freqs.unsqueeze(0)
            feat = torch.cat([torch.sin(ang), torch.cos(ang), x_num.unsqueeze(-1)], dim=-1)
            num_tok = (
                torch.einsum("bni,nid->bnd", feat, self.plr_weight) + self.plr_bias.unsqueeze(0)
            )
            parts.append(num_tok)

        if self.cat_embeddings is not None and self.cat_bias is not None:
            x_cat = x.index_select(1, self._cat_idx_t).long()
            cat_toks = [
                emb(x_cat[:, i].clamp(0, card - 1))
                for i, (emb, card) in enumerate(zip(self.cat_embeddings, self.cat_cards))
            ]
            cat_stack = torch.stack(cat_toks, dim=1) + self.cat_bias.unsqueeze(0)
            parts.append(cat_stack)

        return torch.cat(parts, dim=1)


class TabularJEPAEncoder(nn.Module):
    """Transformer encoder mapping tabular rows (or masked token subsets) to `[B, K, d_model]`."""

    def __init__(
        self,
        num_indices: list[int],
        cardinalities: list[tuple[int, int]],
        d_model: int = 128,
        n_layers: int = 8,
        n_heads: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.005,
        n_reg_tokens: int = 1,
        num_embedding: str = "linear",
        ple_bins: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        plr_n_frequencies: int = 16,
        plr_freq_sigma: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_reg_tokens = int(n_reg_tokens)
        self.n_features = len(num_indices) + len(cardinalities)
        self.n_tokens = self.n_reg_tokens + self.n_features
        self.num_embedding = str(num_embedding)

        if num_embedding == "ple" and len(num_indices) > 0:
            if ple_bins is None:
                raise ValueError("ple_bins must be provided when num_embedding='ple'")
            self.tokenizer: nn.Module = PLETabularTokenizer(
                num_indices=num_indices,
                cardinalities=cardinalities,
                d_model=d_model,
                n_reg_tokens=n_reg_tokens,
                bin_left=ple_bins[0],
                bin_inv_width=ple_bins[1],
                bin_mask=ple_bins[2],
            )
        elif num_embedding == "plr" and len(num_indices) > 0:
            self.tokenizer = PLRTabularTokenizer(
                num_indices=num_indices,
                cardinalities=cardinalities,
                d_model=d_model,
                n_reg_tokens=n_reg_tokens,
                n_frequencies=plr_n_frequencies,
                freq_sigma=plr_freq_sigma,
            )
        else:
            self.tokenizer = TabularTokenizer(
                num_indices=num_indices,
                cardinalities=cardinalities,
                d_model=d_model,
                n_reg_tokens=n_reg_tokens,
            )

        self.pe = SinusoidalPositionalEncoding(d_model=d_model, max_len=max(512, self.n_tokens + 16))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.dropout1 = nn.Dropout(dropout)
        self.layernorm1 = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.layernorm2 = nn.LayerNorm(d_model)

    def embed_tokens(
        self, x: torch.Tensor, masks: list[torch.Tensor] | None = None
    ) -> torch.Tensor:
        tok = self.pe(self.tokenizer(x))
        if masks is not None:
            tok = gather_tokens(tok, masks)
        return tok

    def encode_tokens(
        self, tok: torch.Tensor, return_h: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self.layernorm1(self.dropout1(self.transformer(tok)))
        z = self.layernorm2(self.dropout2(self.fc(h)))
        if return_h:
            return z, h
        return z

    def forward(
        self,
        x: torch.Tensor,
        masks: list[torch.Tensor] | None = None,
        return_h: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        tok = self.embed_tokens(x, masks=masks)
        return self.encode_tokens(tok, return_h=return_h)


class TabularJEPAPredictor(nn.Module):
    """Transformer predictor mapping context latents to masked (and optional visible) targets."""

    def __init__(
        self,
        n_tokens: int,
        d_model: int = 128,
        pred_dim: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.005,
    ) -> None:
        super().__init__()
        self.n_tokens = int(n_tokens)
        self.d_model = int(d_model)
        self.pred_dim = int(pred_dim)

        self.in_proj = nn.Linear(d_model, pred_dim)
        pos_emb = build_1d_sincos_pos_embed(self.n_tokens, self.pred_dim)
        self.pos_embed = nn.Parameter(pos_emb, requires_grad=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=pred_dim,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.post_drop1 = nn.Dropout(dropout)
        self.post_ln1 = nn.LayerNorm(pred_dim)
        self.post_fc = nn.Linear(pred_dim, pred_dim)
        self.post_drop2 = nn.Dropout(dropout)
        self.post_ln2 = nn.LayerNorm(pred_dim)
        self.norm = nn.LayerNorm(pred_dim)
        self.out_proj = nn.Linear(pred_dim, d_model)

    def _encode_sequence(
        self,
        z_ctx: torch.Tensor,
        masks_enc: list[torch.Tensor],
        masks_pred: list[torch.Tensor],
    ) -> tuple[torch.Tensor, int]:
        B = z_ctx.size(0)
        x = self.in_proj(z_ctx)
        pos_full = self.pos_embed.expand(B, -1, -1)
        x = x + gather_tokens(pos_full, masks_enc)
        n_ctxt = x.size(1)

        pos_tgt = gather_tokens(pos_full, masks_pred)
        pred_toks = self.mask_token.expand(pos_tgt.size(0), pos_tgt.size(1), -1) + pos_tgt

        x_rep = x.repeat(len(masks_pred), 1, 1)
        seq = torch.cat([x_rep, pred_toks], dim=1)
        seq = self.post_ln1(self.post_drop1(self.transformer(seq)))
        seq = self.post_ln2(self.post_drop2(self.post_fc(seq)))
        seq = self.norm(seq)
        return seq, n_ctxt

    def forward_all(
        self,
        z_ctx: torch.Tensor,
        masks_enc: list[torch.Tensor],
        masks_pred: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(z_pred_hid, z_pred_vis)` for masked target tokens and visible context tokens."""
        seq, n_ctxt = self._encode_sequence(z_ctx, masks_enc, masks_pred)
        z_pred_vis = self.out_proj(seq[:, :n_ctxt])
        z_pred_hid = self.out_proj(seq[:, n_ctxt:])
        return z_pred_hid, z_pred_vis

    def forward(
        self,
        z_ctx: torch.Tensor,
        masks_enc: list[torch.Tensor],
        masks_pred: list[torch.Tensor],
    ) -> torch.Tensor:
        z_pred_hid, _ = self.forward_all(z_ctx, masks_enc, masks_pred)
        return z_pred_hid


class VarTJEPAPredictor(TabularJEPAPredictor):
    """Variational T-JEPA predictor (Var-T-JEPA, Gögl et al. ICML 2026, arXiv:2603.20111).

    Predicts conditional Gaussian parameters `(mu_hid, logvar_hid)` for masked target tokens,
    enabling heteroscedastic beta-NLL pretraining and NLL-calibrated JEPA-Loc OOD detection.
    """

    def __init__(
        self,
        n_tokens: int,
        d_model: int = 128,
        pred_dim: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.005,
    ) -> None:
        super().__init__(
            n_tokens=n_tokens,
            d_model=d_model,
            pred_dim=pred_dim,
            n_layers=n_layers,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.logvar_proj = nn.Linear(pred_dim, d_model)
        nn.init.zeros_(self.logvar_proj.weight)
        nn.init.zeros_(self.logvar_proj.bias)

    def forward_variational(
        self,
        z_ctx: torch.Tensor,
        masks_enc: list[torch.Tensor],
        masks_pred: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(mu_hid, logvar_hid, mu_vis)`."""
        seq, n_ctxt = self._encode_sequence(z_ctx, masks_enc, masks_pred)
        mu_vis = self.out_proj(seq[:, :n_ctxt])
        hid_seq = seq[:, n_ctxt:]
        mu_hid = self.out_proj(hid_seq)
        logvar_hid = self.logvar_proj(hid_seq).clamp(-4.0, 4.0)
        return mu_hid, logvar_hid, mu_vis


class HLGaussCodec(nn.Module):
    """Histogram Loss with Gaussian Smoothing (Imani & White; Farebrother et al., ICML 2024).

    Transforms scalar regression into bounded soft cross-entropy over Gaussian-smoothed bins,
    providing bounded NaN resilience, tighter conformal intervals, and native quantile outputs.
    """

    def __init__(
        self, y_min: float, y_max: float, n_bins: int = 51, sigma_ratio: float = 0.75
    ) -> None:
        super().__init__()
        self.y_min_orig = float(y_min)
        self.y_max_orig = float(y_max)
        self.n_bins = int(n_bins)
        self.sigma_ratio = float(sigma_ratio)

        span = max(1e-3, self.y_max_orig - self.y_min_orig)
        pad = 0.05 * span
        lo = self.y_min_orig - pad
        hi = self.y_max_orig + pad
        edges = torch.linspace(lo, hi, self.n_bins + 1, dtype=torch.float32)
        centers = 0.5 * (edges[:-1] + edges[1:])
        width = (hi - lo) / float(self.n_bins)
        self.sigma = float(sigma_ratio) * width

        self.register_buffer("edges", edges)
        self.register_buffer("centers", centers)

    def target_to_probs(self, y: torch.Tensor) -> torch.Tensor:
        y_clamped = y.clamp(float(self.edges[0]), float(self.edges[-1]))
        denom = math.sqrt(2.0) * self.sigma
        cdf = 0.5 * (1.0 + torch.erf((self.edges - y_clamped.unsqueeze(-1)) / denom))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def loss_from_logits(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        target_p = self.target_to_probs(y)
        if logits.ndim == 3:
            target_p = target_p.unsqueeze(1)
        log_p = F.log_softmax(logits, dim=-1)
        return -(target_p * log_p).sum(dim=-1)

    def probs_to_mean_std(self, probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = (probs * self.centers).sum(dim=-1)
        var = (probs * (self.centers - mean.unsqueeze(-1)).square()).sum(dim=-1)
        return mean, var.clamp_min(1e-12).sqrt()

    def probs_to_quantiles(self, probs: torch.Tensor, quantiles: list[float]) -> torch.Tensor:
        cdf = torch.cumsum(probs, dim=-1)
        cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=-1)
        cdf[:, -1] = 1.0
        out = []
        for q in quantiles:
            qf = float(min(max(q, 1e-6), 1.0 - 1e-6))
            idx = (cdf < qf).sum(dim=-1).clamp(1, self.n_bins)
            lo_c = cdf.gather(1, (idx - 1).unsqueeze(-1)).squeeze(-1)
            hi_c = cdf.gather(1, idx.unsqueeze(-1)).squeeze(-1)
            frac = ((qf - lo_c) / (hi_c - lo_c).clamp_min(1e-8)).clamp(0.0, 1.0)
            val = self.edges[idx - 1] + frac * (self.edges[idx] - self.edges[idx - 1])
            out.append(val)
        return torch.stack(out, dim=-1)


class LinearPerFeatureAdapter(nn.Module):
    """Per-token linear readout collapsing `[B, T, d]` -> `[B, T]`."""

    def __init__(self, n_tokens: int, d_model: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_tokens, d_model))
        self.bias = nn.Parameter(torch.zeros(n_tokens))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return (z * self.weight.unsqueeze(0)).sum(dim=-1) + self.bias.unsqueeze(0)


class BatchEnsembleLinear(nn.Module):
    """BatchEnsemble linear layer (Wen et al., ICLR 2020; TabM, Gorishniy et al., ICLR 2025)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        k: int,
        init_r: str = "ones",
        use_s: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.k = int(k)
        self.use_s = bool(use_s)

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        self.r = nn.Parameter(torch.ones(k, in_features))
        if init_r == "rademacher":
            with torch.no_grad():
                self.r.copy_(torch.randint(0, 2, (k, in_features)).float() * 2.0 - 1.0)
        elif init_r == "normal":
            nn.init.normal_(self.r, mean=1.0, std=0.5)

        if self.use_s:
            self.s = nn.Parameter(torch.ones(k, out_features))
        else:
            self.register_parameter("s", None)

        bound = 1.0 / math.sqrt(in_features)
        self.bias = nn.Parameter(torch.empty(k, out_features))
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = x * self.r.unsqueeze(0)
        y = F.linear(xr, self.weight)
        if self.s is not None:
            y = y * self.s.unsqueeze(0)
        return y + self.bias.unsqueeze(0)


class TabMHead(nn.Module):
    """Parameter-efficient TabM multi-head ensemble producing `[B, k, out_dim]` predictions."""

    def __init__(
        self,
        input_shape: tuple[int, ...],
        out_dim: int = 1,
        k: int = 16,
        hidden_dim: int = 256,
        n_hidden: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.k = int(k)
        self.out_dim = int(out_dim)
        if len(input_shape) == 1:
            self.adapter: nn.Module = nn.Identity()
            in_dim = int(input_shape[0])
        elif len(input_shape) == 2:
            n_tokens, d_model = int(input_shape[0]), int(input_shape[1])
            self.adapter = LinearPerFeatureAdapter(n_tokens, d_model)
            in_dim = n_tokens
        else:
            raise ValueError(f"Expected 1D or 2D input shape, got {input_shape}")

        blocks: list[nn.Module] = []
        d_prev = in_dim
        for i in range(n_hidden):
            blocks.append(
                BatchEnsembleLinear(
                    d_prev,
                    hidden_dim,
                    k=k,
                    init_r="rademacher" if i == 0 else "ones",
                    use_s=True,
                )
            )
            blocks.append(nn.LayerNorm(hidden_dim))
            blocks.append(nn.SiLU())
            if dropout > 0.0:
                blocks.append(nn.Dropout(dropout))
            d_prev = hidden_dim
        self.blocks = nn.Sequential(*blocks)

        self.out_weight = nn.Parameter(torch.empty(k, hidden_dim, out_dim))
        self.out_bias = nn.Parameter(torch.zeros(k, out_dim))
        bound = 1.0 / math.sqrt(hidden_dim)
        nn.init.uniform_(self.out_weight, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.adapter(x)
        hk = h0.unsqueeze(1).expand(-1, self.k, -1)
        hk = self.blocks(hk)
        out = torch.einsum("bkh,kho->bko", hk, self.out_weight) + self.out_bias.unsqueeze(0)
        return out.squeeze(-1) if self.out_dim == 1 else out


class FineTuneTabM(nn.Module):
    """End-to-end fine-tunable JEPA encoder + TabM ensemble head with optional PLE/raw skip."""

    def __init__(
        self,
        encoder: TabularJEPAEncoder,
        out_dim: int,
        k: int = 16,
        hidden_dim: int = 256,
        n_hidden: int = 3,
        dropout: float = 0.1,
        skip_dim: int = 0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.skip_dim = int(skip_dim)
        self.out_dim = int(out_dim)
        self.k = int(k)
        n_tokens = encoder.n_tokens
        d_model = encoder.d_model

        if self.skip_dim > 0:
            self.tok_adapter: LinearPerFeatureAdapter | None = LinearPerFeatureAdapter(
                n_tokens, d_model
            )
            self.head_tabm = TabMHead(
                input_shape=(n_tokens + self.skip_dim,),
                out_dim=out_dim,
                k=k,
                hidden_dim=hidden_dim,
                n_hidden=n_hidden,
                dropout=dropout,
            )
        else:
            self.tok_adapter = None
            self.head_tabm = TabMHead(
                input_shape=(n_tokens, d_model),
                out_dim=out_dim,
                k=k,
                hidden_dim=hidden_dim,
                n_hidden=n_hidden,
                dropout=dropout,
            )

    def forward_from_embeddings(
        self, z: torch.Tensor, x_skip: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.skip_dim > 0:
            assert self.tok_adapter is not None and x_skip is not None
            z_tok = self.tok_adapter(z)
            return self.head_tabm(torch.cat([z_tok, x_skip], dim=1))
        return self.head_tabm(z)

    def forward(
        self, x_jepa: torch.Tensor, x_skip: torch.Tensor | None = None
    ) -> torch.Tensor:
        z = self.encoder(x_jepa)
        return self.forward_from_embeddings(z, x_skip)


class MissingAwareTabM(nn.Module):
    """JEPA encoder + optional PLE skip + TabM head in which any subset of columns may be hidden.

    A hidden column contributes nothing but its missing flag: its token is replaced by a learned
    per-column mask token and its skip features are zeroed, so imputed placeholders never leak in.
    """

    def __init__(
        self,
        encoder: TabularJEPAEncoder,
        out_dim: int,
        skip_slices: list[tuple[int, int]],
        raw_to_tok: dict[int, int],
        k: int = 16,
        hidden_dim: int = 256,
        n_hidden: int = 3,
        dropout: float = 0.1,
        use_skip: bool = True,
    ) -> None:
        super().__init__()
        n_cols = len(skip_slices)
        self.use_skip = bool(use_skip)
        self.net = FineTuneTabM(
            encoder, out_dim, k=k, hidden_dim=hidden_dim, n_hidden=n_hidden, dropout=dropout,
            skip_dim=(skip_slices[-1][1] if use_skip else 0) + n_cols,
        )
        self.mask_token = nn.Parameter(torch.empty(encoder.n_tokens, encoder.d_model))
        nn.init.normal_(self.mask_token, std=0.02)
        col_of_skip = [c for c, (s, e) in enumerate(skip_slices) for _ in range(e - s)]
        self.register_buffer("col_of_skip", torch.tensor(col_of_skip, dtype=torch.long), persistent=False)
        self.register_buffer(
            "tok_of_col", torch.tensor([raw_to_tok[c] for c in range(n_cols)], dtype=torch.long),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, x_skip: torch.Tensor, miss: torch.Tensor) -> torch.Tensor:
        """`x [B, D]`, `x_skip [B, S]`, boolean `miss [B, D]` in raw column order -> `[B, k, ...]`."""
        encoder = self.net.encoder
        tok = encoder.embed_tokens(x)
        hidden = torch.zeros(tok.shape[:2], dtype=torch.bool, device=tok.device)
        hidden[:, self.tok_of_col] = miss
        tok = torch.where(hidden.unsqueeze(-1), self.mask_token.unsqueeze(0), tok)
        skip = miss.to(x_skip.dtype)
        if self.use_skip:
            skip = torch.cat([x_skip.masked_fill(miss[:, self.col_of_skip], 0.0), skip], dim=1)
        return self.net.forward_from_embeddings(encoder.encode_tokens(tok), skip)


class TabularMLP(nn.Module):
    """Standard 4-layer ReLU + Dropout + BatchNorm1d tabular readout head."""

    def __init__(
        self,
        input_shape: tuple[int, ...],
        out_dim: int = 1,
        hidden_dim: int = 256,
        n_hidden: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        if len(input_shape) == 1:
            self.adapter: nn.Module = nn.Identity()
            in_dim = int(input_shape[0])
        elif len(input_shape) == 2:
            n_tokens, d_model = int(input_shape[0]), int(input_shape[1])
            self.adapter = LinearPerFeatureAdapter(n_tokens, d_model)
            in_dim = n_tokens
        else:
            raise ValueError(f"Expected 1D or 2D input shape, got {input_shape}")

        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim)]
        for _ in range(n_hidden - 1):
            layers.extend(
                [
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.BatchNorm1d(hidden_dim),
                ]
            )
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(self.adapter(x))
        out = self.head(h)
        return out.squeeze(-1) if self.out_dim == 1 else out


class FineTuneTabJEPA(nn.Module):
    """End-to-end fine-tunable encoder + TabularMLP head with optional raw-feature residual skip."""

    def __init__(
        self,
        encoder: TabularJEPAEncoder,
        out_dim: int,
        hidden_dim: int = 256,
        n_hidden: int = 4,
        dropout: float = 0.1,
        raw_dim: int = 0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.raw_dim = int(raw_dim)
        self.out_dim = int(out_dim)
        n_tokens = encoder.n_tokens
        d_model = encoder.d_model

        if self.raw_dim > 0:
            self.tok_adapter: LinearPerFeatureAdapter | None = LinearPerFeatureAdapter(
                n_tokens, d_model
            )
            self.head_mlp = TabularMLP(
                input_shape=(n_tokens + self.raw_dim,),
                out_dim=out_dim,
                hidden_dim=hidden_dim,
                n_hidden=n_hidden,
                dropout=dropout,
            )
        else:
            self.tok_adapter = None
            self.head_mlp = TabularMLP(
                input_shape=(n_tokens, d_model),
                out_dim=out_dim,
                hidden_dim=hidden_dim,
                n_hidden=n_hidden,
                dropout=dropout,
            )

    def forward_from_embeddings(
        self, z: torch.Tensor, x_raw: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.raw_dim > 0:
            assert self.tok_adapter is not None and x_raw is not None
            z_tok = self.tok_adapter(z)
            return self.head_mlp(torch.cat([z_tok, x_raw], dim=1))
        return self.head_mlp(z)

    def forward(
        self, x_jepa: torch.Tensor, x_raw: torch.Tensor | None = None
    ) -> torch.Tensor:
        z = self.encoder(x_jepa)
        return self.forward_from_embeddings(z, x_raw)
