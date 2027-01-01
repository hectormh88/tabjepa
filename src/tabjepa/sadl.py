"""Native PyTorch implementation of SADL (Supply And Demand Loss) for non-BN Transformers.

Reference:
  Sun et al., "SADL: On the Demand-Supply Geometry of Representation Collapse"
  (arXiv:2611.21596, https://github.com/zju3dv/SADL, MIT License).

Implements:
  - `VISRegularizer(eps=1e-12)`: Variance/Shape/Center sliced Gaussianity regularizer
    that cleanly escapes the non-BatchNorm LayerNorm `Z ≈ 0` saddle point.
  - `SADLRegularizer`: One-sided free-energy supply–demand bridge matching encoder
    min-cut capacity `min(k_exc(H), k_tr(H, sg(Z)))` to projector endpoint demand `q(Z)`.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@contextmanager
def no_dropout(module: nn.Module) -> Iterator[None]:
    """Temporarily disable Dropout and MultiheadAttention dropout without touching BN/eval flags.

    Closes the non-BN `.train()` vs `.eval()` dropout capacity illusion (`zju3dv/SADL#16`)
    while preserving gradient flow through the encoder.
    """
    saved_drop: list[tuple[nn.Module, bool]] = []
    saved_mha: list[tuple[nn.MultiheadAttention, float]] = []
    for sub in module.modules():
        if isinstance(
            sub, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)
        ):
            saved_drop.append((sub, sub.training))
            sub.training = False
        elif isinstance(sub, nn.MultiheadAttention) and sub.dropout > 0.0:
            saved_mha.append((sub, float(sub.dropout)))
            sub.dropout = 0.0
    try:
        yield
    finally:
        for sub, was_training in saved_drop:
            sub.training = was_training
        for mha, orig_p in saved_mha:
            mha.dropout = orig_p


@torch.no_grad()
def compute_representation_health(
    embeddings: np.ndarray | torch.Tensor,
    dead_var_threshold: float = 1e-4,
    collapse_std_threshold: float = 1e-3,
    collapse_dead_pct: float = 0.5,
) -> dict[str, float | bool]:
    """Compute amplitude-gated representation health diagnostics (`SADL#16` guard).

    Scale-invariant `RankMe` can stay deceptively high on micro-amplitude numerical noise
    when dimensions collapse (`std < 1e-3`). `gated_rankme` zeroes out `rankme` whenever
    amplitude collapse is detected via `dead_dims_pct` or `mean_dim_std`.
    """
    if isinstance(embeddings, torch.Tensor):
        z = embeddings.detach().float().cpu().numpy()
    else:
        z = np.asarray(embeddings, dtype=np.float32)
    if z.ndim == 3:
        z_flat = z.reshape(z.shape[0], -1)
    elif z.ndim == 2:
        z_flat = z
    else:
        raise ValueError(f"Expected 2D or 3D embeddings, got shape {z.shape}")

    n_rows, n_cols = z_flat.shape
    if n_rows > 4096:
        rng = np.random.default_rng(0)
        z_sub = z_flat[rng.choice(n_rows, size=4096, replace=False)]
    else:
        z_sub = z_flat

    dim_var = np.var(z_sub, axis=0)
    mean_dim_var = float(np.mean(dim_var))
    mean_dim_std = float(np.mean(np.sqrt(np.maximum(dim_var, 0.0))))
    dead_dims_pct = float(np.mean(dim_var < dead_var_threshold))

    t = torch.from_numpy(z_sub - z_sub.mean(axis=0, keepdims=True)).double()
    if t.size(1) > 4096:
        gram = t @ t.T
        eigvals = torch.linalg.eigvalsh(gram).clamp_min(0.0)
        s = torch.sqrt(eigvals)
    else:
        s = torch.linalg.svdvals(t)
    s_sum = s.sum().clamp_min(1e-12)
    p = s / s_sum
    rankme = float(torch.exp(-(p * torch.log(p + 1e-7)).sum()).item())

    collapsed = bool(dead_dims_pct >= collapse_dead_pct or mean_dim_std < collapse_std_threshold)
    gated_rankme = 0.0 if collapsed else rankme
    return {
        "rankme": rankme,
        "gated_rankme": gated_rankme,
        "dead_dims_pct": dead_dims_pct,
        "mean_dim_var": mean_dim_var,
        "mean_dim_std": mean_dim_std,
        "amplitude_collapsed": collapsed,
        "n_dims": float(n_cols),
    }


class VISRegularizer(nn.Module):
    """Variance/Shape/Center sliced Gaussianity regularizer over `(T, B, D)` tensors."""

    def __init__(
        self,
        num_proj: int = 256,
        scale_weight: float = 1.0,
        shape_weight: float = 1.0,
        center_weight: float = 1.0,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.num_proj = int(num_proj)
        self.scale_weight = float(scale_weight)
        self.shape_weight = float(shape_weight)
        self.center_weight = float(center_weight)
        self.eps = float(eps)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 3:
            raise ValueError(f"VISRegularizer expects (T, B, D), got {tuple(values.shape)}")
        _, batch_size, dim = values.shape
        if batch_size < 2:
            raise ValueError("VISRegularizer requires batch_size >= 2")

        v32 = values.float()
        mean = v32.mean(dim=1, keepdim=True)
        centered = v32 - mean
        std = centered.square().mean(dim=1).clamp_min(self.eps).sqrt()
        scale_loss = (std - 1.0).square().mean()
        center_loss = mean.square().mean()

        normalized = centered / std.detach().unsqueeze(1).clamp_min(self.eps)
        directions = F.normalize(
            torch.randn(dim, self.num_proj, device=values.device, dtype=torch.float32),
            dim=0,
            eps=1e-8,
        )
        ordered = (normalized @ directions).sort(dim=1).values
        idx = torch.arange(batch_size, device=values.device, dtype=torch.float32)
        probs = (idx + 0.5) / float(batch_size)
        gaussian = (torch.erfinv(2.0 * probs - 1.0) * math.sqrt(2.0)).view(1, batch_size, 1)
        shape_loss = (ordered - gaussian).square().mean()

        return (
            self.scale_weight * scale_loss
            + self.shape_weight * shape_loss
            + self.center_weight * center_loss
        )


def _safe_cholesky(mat: torch.Tensor) -> torch.Tensor:
    """Stable Cholesky factorization with tiny escalating diagonal jitter if needed."""
    chol, info = torch.linalg.cholesky_ex(mat)
    if not bool((info > 0).any().item()):
        return chol
    d = mat.size(-1)
    eye = torch.eye(d, device=mat.device, dtype=mat.dtype)
    for jitter in (1e-5, 1e-4, 1e-3, 1e-2):
        chol, info = torch.linalg.cholesky_ex(mat + jitter * eye)
        if not bool((info > 0).any().item()):
            return chol
    # Final fallback: eigen-clamped SPD
    eigvals, eigvecs = torch.linalg.eigh(mat)
    spd = (eigvecs * eigvals.clamp_min(1e-4).unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
    return torch.linalg.cholesky(spd)


class SADLRegularizer(nn.Module):
    """Supply And Demand Loss (`reference_excitation_free_energy`) for tabular Transformers.

    Operates on unmasked full-row `(h_full [B, T, D], z_full [B, T, D])`:
      - Demand term `D(Z)` via `VISRegularizer` on `[T, B, D]`.
      - Supply bridge matches `min(k_exc(H), k_tr(H, sg(Z)))` against detached
        endpoint demand `q = external_demand^(1-alpha) * q_exc^alpha`.
    """

    def __init__(
        self,
        demand_weight: float = 0.2,
        supply_weight: float = 0.05,
        num_proj: int = 256,
        visreg_eps: float = 1e-12,
        ridge: float = 1e-3,
        snr: float = 9.0,
        demand_alpha: float = 0.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.demand_reg = VISRegularizer(num_proj=num_proj, eps=visreg_eps)
        self.demand_weight = float(demand_weight)
        self.supply_weight = float(supply_weight)
        self.ridge = float(ridge)
        self.snr = float(snr)
        self.demand_alpha = float(demand_alpha)
        self.eps = float(eps)
        self._d0_cache: dict[tuple[int, int, str], torch.Tensor] = {}

    def _collapse_reference(self, z_tbd: torch.Tensor) -> torch.Tensor:
        """Return reference loss `D(0)` at total collapse without altering RNG state."""
        key = (int(z_tbd.shape[1]), int(z_tbd.shape[2]), str(z_tbd.device))
        if key in self._d0_cache:
            return self._d0_cache[key]
        devices = (
            [z_tbd.device.index]
            if z_tbd.device.type == "cuda" and z_tbd.device.index is not None
            else []
        )
        with torch.no_grad(), torch.random.fork_rng(devices=devices, enabled=True):
            torch.manual_seed(0)
            zeros = torch.zeros(1, z_tbd.shape[1], z_tbd.shape[2], device=z_tbd.device, dtype=torch.float32)
            d0 = self.demand_reg(zeros).detach().clamp_min(self.eps)
        self._d0_cache[key] = d0
        return d0

    def _excitation_capacity(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute finite-SNR relative excitation capacity and centered covariance."""
        n, d = flat.shape
        centered = flat - flat.mean(dim=0, keepdim=True)
        cov = (centered.T @ centered) / float(n)
        energy = flat.square().mean().clamp_min(self.eps)
        eye = torch.eye(d, device=flat.device, dtype=torch.float32)
        _, logdet = torch.linalg.slogdet(eye + self.snr * (cov / energy))
        cap = (logdet / (float(d) * math.log1p(self.snr))).clamp(0.0, 1.0)
        return cap, centered, cov

    def _canonical_transmission(
        self,
        h_c: torch.Tensor,
        cov_h: torch.Tensor,
        z_c: torch.Tensor,
        cov_z: torch.Tensor,
    ) -> torch.Tensor:
        """Compute regularized CCA channel transmission `k_tr(H, sg(Z))`."""
        n, d = h_c.shape
        cov_hz = (h_c.T @ z_c) / float(n)
        eye = torch.eye(d, device=h_c.device, dtype=torch.float32)
        scale_h = cov_h.diagonal().mean().detach().clamp_min(self.eps)
        scale_z = cov_z.diagonal().mean().detach().clamp_min(self.eps)
        chol_h = _safe_cholesky(cov_h / scale_h + self.ridge * eye)
        chol_z = _safe_cholesky(cov_z / scale_z + self.ridge * eye)
        cov_hz_norm = cov_hz / torch.sqrt(scale_h * scale_z)
        left_w = torch.linalg.solve_triangular(chol_h, cov_hz_norm, upper=False)
        canon = torch.linalg.solve_triangular(chol_z, left_w.T, upper=False).T
        gram = canon @ canon.T
        _, logdet = torch.linalg.slogdet(eye + self.snr * gram)
        return (logdet / (float(d) * math.log1p(self.snr))).clamp(0.0, 1.0)

    def forward(
        self,
        h_full: torch.Tensor,
        z_full: torch.Tensor,
        demand_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Compute SADL total loss and supply/demand diagnostics in strict float32."""
        with torch.autocast(device_type=z_full.device.type, enabled=False):
            h32 = h_full.float()
            z32 = z_full.float()
            # VISReg expects [T, B, D] (pure sample-wise across B per token t)
            z_tbd = z32.transpose(0, 1)
            demand_loss = self.demand_reg(z_tbd)

            if demand_only or self.supply_weight <= 0.0:
                total = self.demand_weight * demand_loss
                zero = torch.zeros((), device=z_full.device, dtype=torch.float32)
                return {
                    "loss": total,
                    "demand_loss": demand_loss.detach(),
                    "bridge_loss": zero,
                    "supply_k": zero,
                    "demand_q": zero,
                }

            # Flatten [B, T, D] -> [B*T, D] matching verified full_tokens SADL protocol
            h_flat = h32.reshape(-1, h32.size(-1))
            z_flat_det = z32.detach().reshape(-1, z32.size(-1))

            k_exc, h_c, cov_h = self._excitation_capacity(h_flat)
            with torch.no_grad():
                q_exc, z_c, cov_z = self._excitation_capacity(z_flat_det)
            k_tr = self._canonical_transmission(h_c, cov_h, z_c, cov_z)
            mincut_k = torch.minimum(k_exc, k_tr)

            d0 = self._collapse_reference(z_tbd)
            output_free_energy = (demand_loss.detach() / d0).clamp_min(0.0)
            external_demand = (1.0 - output_free_energy).clamp(0.0, 1.0)
            target_q = (
                external_demand.pow(1.0 - self.demand_alpha)
                * q_exc.pow(self.demand_alpha)
            )

            gap = F.relu(
                -torch.log(mincut_k + self.eps) - (-torch.log(target_q + self.eps))
            )
            bridge_loss = gap.square()
            total = self.demand_weight * demand_loss + self.supply_weight * bridge_loss

            return {
                "loss": total,
                "demand_loss": demand_loss.detach(),
                "bridge_loss": bridge_loss.detach(),
                "supply_k": mincut_k.detach(),
                "demand_q": target_q.detach(),
            }


class SIGRegRegularizer(nn.Module):
    """Sketched Isotropic Gaussian Regularization (`LeJEPA`, Balestriero & LeCun, arXiv:2511.08544).

    Uses random 1D unit projections and the Epps-Pulley characteristic-function goodness-of-fit
    distance to standard isotropic Gaussian `N(0, I)` in `O(N * d * M)` linear time and memory.
    """

    def __init__(
        self,
        num_proj: int = 256,
        n_knots: int = 17,
        t_max: float = 5.0,
        weight: float = 0.5,
        max_tokens: int = 2048,
    ) -> None:
        super().__init__()
        self.num_proj = int(num_proj)
        self.weight = float(weight)
        self.max_tokens = int(max_tokens)

        t = torch.linspace(0.0, float(t_max), int(n_knots), dtype=torch.float32)
        dt = float(t_max) / float(max(1, n_knots - 1))
        trap_w = torch.full_like(t, dt)
        trap_w[0] = 0.5 * dt
        trap_w[-1] = 0.5 * dt
        sym_w = trap_w * 2.0
        sym_w[0] = trap_w[0]
        phi0 = torch.exp(-0.5 * t.square())

        self.register_buffer("t_grid", t)
        self.register_buffer("phi0", phi0)
        self.register_buffer("quad_w", sym_w * phi0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Compute weighted Epps-Pulley isotropic Gaussianity loss strictly in float32."""
        with torch.autocast(device_type=z.device.type, enabled=False):
            zf = z.float().reshape(-1, z.size(-1))
            if zf.size(0) > self.max_tokens:
                idx = torch.randperm(zf.size(0), device=zf.device)[: self.max_tokens]
                zf = zf[idx]
            d = zf.size(-1)
            u = F.normalize(
                torch.randn(d, self.num_proj, device=zf.device, dtype=torch.float32),
                dim=0,
                eps=1e-8,
            )
            proj = zf @ u  # [N, M]
            angles = proj.unsqueeze(-1) * self.t_grid  # [N, M, K]
            ecf_cos = torch.cos(angles).mean(dim=0)
            ecf_sin = torch.sin(angles).mean(dim=0)
            err = (ecf_cos - self.phi0.unsqueeze(0)).square() + ecf_sin.square()
            stat = (err * self.quad_w.unsqueeze(0)).sum(dim=-1).mean()
            return self.weight * stat

