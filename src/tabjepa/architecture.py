"""Clean-room PyTorch tabular JEPA architecture (Encoder, Predictor, Readout heads).

Design highlights:
  - 100% GPU-native tokenization (no CPU one-hot encoding inside forward passes).
  - Returns post-transformer `H` cleanly via `return_h=True` for SADL (no fragile hooks).
  - Predictor positional embeddings span ALL `T = n_reg_tokens + D` tokens so every
    single feature column (`1..D`) participates in masked pretraining, OOD detection,
    and missing-value latent imputation (fixing the upstream last-column blind spot).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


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
    """Maps mixed numerical + categorical rows `[B, D]` into `[B, n_reg + D, d_model]` tokens.

    Token ordering:
      - `0 .. n_reg_tokens - 1`                     : learnable `[REG]` tokens
      - `n_reg_tokens .. n_reg_tokens + n_num - 1`  : numerical feature projections
      - `n_reg_tokens + n_num .. n_reg_tokens + D-1`: categorical embeddings
    """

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
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_reg_tokens = int(n_reg_tokens)
        self.n_features = len(num_indices) + len(cardinalities)
        self.n_tokens = self.n_reg_tokens + self.n_features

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

    def forward_all(
        self,
        z_ctx: torch.Tensor,
        masks_enc: list[torch.Tensor],
        masks_pred: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(z_pred_hid, z_pred_vis)` for masked target tokens and visible context tokens."""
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


class LinearPerFeatureAdapter(nn.Module):
    """Per-token linear readout collapsing `[B, T, d]` -> `[B, T]`."""

    def __init__(self, n_tokens: int, d_model: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_tokens, d_model))
        self.bias = nn.Parameter(torch.zeros(n_tokens))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return (z * self.weight.unsqueeze(0)).sum(dim=-1) + self.bias.unsqueeze(0)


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
