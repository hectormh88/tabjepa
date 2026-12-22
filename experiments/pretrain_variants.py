"""Pretraining variants on top of tabjepa v0.2, evaluated with a linear probe and zero-label OOD.

  base  : pooled SIGReg (v0.2 behaviour; all columns share one point cloud)
  col   : SIGReg applied per column token after removing the column mean
  polar : PolarReg-naive (arXiv:2611.31216, eqs. 4-5), applied per column token
  res   : ResidualPred identity-biased predictor attention (arXiv:2610.02344, sec. 6.1); combine as `col-res`
Usage: pretrain_variants.py <dataset> <seed> <cache dir> <variant> [...]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import save
from data import load
from scipy.stats import beta, chi
from sklearn.metrics import roc_auc_score

import tabjepa.pretrain as P
from tabjepa.architecture import TabularJEPAPredictor
from tabjepa.config import profile_dataset, resolve_config
from tabjepa.preprocess import TabularPreprocessor
from tabjepa.sadl import SIGRegRegularizer
from tabjepa.superpowers import JEPALocOODDetector

DEV = torch.device("cuda")
MAX_COLS = 16  # column tokens regularised per step (random subset) to bound memory


def _columns(z: torch.Tensor) -> torch.Tensor:
    z = z.float()
    if z.size(1) > MAX_COLS:
        z = z[:, torch.randperm(z.size(1), device=z.device)[:MAX_COLS]]
    return z - z.mean(0, keepdim=True)


class ColumnSIGReg(SIGRegRegularizer):
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            zc = _columns(z)
            u = F.normalize(torch.randn(zc.size(-1), 128, device=z.device), dim=0)
            a = (zc @ u).unsqueeze(-1) * self.t_grid  # [B, T, M, K]
            err = (torch.cos(a).mean(0) - self.phi0).square() + torch.sin(a).mean(0).square()
            return self.weight * (err * self.quad_w).sum(-1).mean()


class ColumnPolarReg(nn.Module):
    """Match magnitudes to chi_d and pairwise cosines to the uniform-sphere law, one column at a time."""

    def __init__(self, num_proj: int = 0, weight: float = 0.5, l_rho: float = 0.045, l_ang: float = 20.0) -> None:
        super().__init__()
        self.l_rho, self.l_ang, self.q = l_rho, l_ang, {}

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            zc = _columns(z).transpose(0, 1)  # [T, B, d]
            B, d = zc.shape[1:]
            iu = torch.triu_indices(B, B, 1, device=z.device)
            if B not in self.q:
                n = iu.size(1)
                self.q[B] = (
                    torch.tensor(chi.ppf((np.arange(B) + 0.5) / B, d), dtype=torch.float32, device=z.device),
                    torch.tensor(2 * beta.ppf((np.arange(n) + 0.5) / n, (d - 1) / 2, (d - 1) / 2) - 1,
                                 dtype=torch.float32, device=z.device))
            q_rho, q_ang = self.q[B]
            rho = zc.norm(dim=-1)
            unit = zc / rho.unsqueeze(-1).clamp_min(1e-6)
            s = (unit @ unit.transpose(1, 2))[:, iu[0], iu[1]].sort(-1).values
            return self.l_rho * (rho.sort(-1).values - q_rho).square().mean() + self.l_ang * (s - q_ang).square().mean()


class ResidualPredictor(TabularJEPAPredictor):
    """Adds a learnable diagonal bias (init 10) to every attention logit matrix."""

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.identity_bias = nn.Parameter(torch.tensor(10.0))

    def _encode_sequence(self, z_ctx, masks_enc, masks_pred):
        base = self.transformer.forward
        self.transformer.forward = lambda s: base(  # type: ignore[method-assign]
            s, mask=self.identity_bias * torch.eye(s.size(1), device=s.device, dtype=s.dtype))
        try:
            return super()._encode_sequence(z_ctx, masks_enc, masks_pred)
        finally:
            del self.transformer.forward


def erank(M: torch.Tensor) -> float:
    s = torch.linalg.svdvals((M - M.mean(0)).double()) ** 2
    p = s / s.sum()
    return float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum()))


def ridge_probe(E: list[torch.Tensor], y: list[np.ndarray], reg: bool) -> tuple[float, float]:
    """Closed-form linear probe on flattened tokens; the penalty is chosen on validation."""
    mu, sd = E[0].mean(0), E[0].std(0).clamp_min(1e-5)
    A = [torch.cat([(e - mu) / sd, torch.ones(len(e), 1, device=DEV)], 1) for e in E]
    yt = [torch.from_numpy(t).to(DEV) for t in y]
    T = yt[0].float().unsqueeze(1) if reg else F.one_hot(yt[0].long()).float()
    G, b, best = (A[0].T @ A[0]).double(), (A[0].T @ T).double(), None
    for lam in (1e1, 1e2, 1e3, 1e4, 1e5):
        W = torch.linalg.solve(G + lam * torch.eye(len(G), device=DEV, dtype=torch.float64), b).float()
        s = [float((-(a @ W).squeeze(1).sub(t).square().mean().sqrt()) if reg else ((a @ W).argmax(1) == t).float().mean())
             for a, t in zip(A[1:], yt[1:])]
        if best is None or s[0] > best[0]:
            best = (s[0], s[1])
    return best


def main() -> None:
    ds, seed, cache = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    torch.set_float32_matmul_precision("high")
    d = load(ds)
    pre = TabularPreprocessor(cat_features=d["cat"]).fit(d["X"][0], d["y"][0], task_type=d["task"])
    J = [pre.transform(x)[0] for x in d["X"]]
    y = [pre.transform_target(t) for t in d["y"]]
    num = J[0][:, pre.num_indices_] if pre.num_indices_ else None
    prof = profile_dataset(num, len(J[0]), pre.n_features_in_, len(pre.cat_indices_), 0.0, pre.task_type_,
                           len(pre.classes_) if pre.classes_ is not None else 1)
    r = np.random.default_rng(300)
    orig = (P.SIGRegRegularizer, P.TabularJEPAPredictor)
    for variant in sys.argv[4:]:
        parts = variant.split("-")
        cfg = resolve_config(prof, anti_collapse="auto" if variant == "base" else "sigreg")
        P.SIGRegRegularizer = ColumnSIGReg if "col" in parts else ColumnPolarReg if "polar" in parts else orig[0]
        P.TabularJEPAPredictor = ResidualPredictor if "res" in parts else orig[1]
        X = [pre.transform_for_model(j, cfg.num_embedding) for j in J]
        t0 = time.perf_counter()
        pt = P.pretrain_tabjepa(X[0], pre.num_indices_, pre.cardinalities_, cfg, seed, DEV, ple_bins=pre.ple_bins_tuple())
        sec, enc = time.perf_counter() - t0, pt["target_encoder"]
        torch.save(enc.state_dict(), cache / f"enc_{ds}_{variant}_s{seed}.pt")
        E = [torch.from_numpy(P.extract_embeddings(enc, x, DEV)).to(DEV) for x in X]
        row = float((E[1] - E[1].mean(0)).square().sum() / (E[1] - E[1].mean((0, 1))).square().sum())
        rank = float(np.mean([erank(E[1][:, t]) for t in range(1, E[1].size(1))]))
        va, te = ridge_probe([e.flatten(1) for e in E], y, d["task"] == "regression")
        del E
        det = JEPALocOODDetector(n_splits=10, seed=0).fit(pt["context_encoder"], enc, pt["predictor"], X[0], device=DEV)
        A = X[2][:2500]
        swap = np.stack([A[r.permutation(len(A)), c] for c in range(A.shape[1])], 1)
        so = [det._raw_scores(pt["context_encoder"], enc, pt["predictor"], a, DEV) for a in (A, swap)]
        auc = float(roc_auc_score(np.repeat([0, 1], len(A)), np.concatenate(so)))
        res = dict(dataset=ds, seed=seed, variant=variant, anti_collapse=cfg.anti_collapse, probe_val=va, probe_test=te,
                   row_var_share=row, per_col_erank=rank, ood_colswap=auc, pretrain_sec=sec)
        save("pretrain", f"{ds}_s{seed}_{variant}", res)
        print("OK", {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}, flush=True)


if __name__ == "__main__":
    main()
