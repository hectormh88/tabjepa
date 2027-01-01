"""TabJEPA native superpowers: Missing-Value Latent Imputation, JEPA-Loc OOD, and S²-JEPA Search.

References:
  - JEPA-Loc: arXiv:2612.05238 (Dec 2026) — zero-label predictive inconsistency anomaly detection.
  - S²-JEPA : arXiv:2612.29447 (ICLR 2027) — curvature-paced self-sparsifying JEPA codes.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

from tabjepa.architecture import (
    TabularJEPAEncoder,
    TabularJEPAPredictor,
    VarTJEPAPredictor,
    gather_tokens,
)
from tabjepa.objectives import sample_feature_masks_gpu
from tabjepa.pretrain import extract_embeddings, set_all_seeds
from tabjepa.sadl import SIGRegRegularizer, no_dropout


@torch.inference_mode()
def latent_impute_embeddings(
    ctx_enc: TabularJEPAEncoder,
    tgt_enc: TabularJEPAEncoder,
    predictor: TabularJEPAPredictor,
    X_jepa_imp: np.ndarray,
    miss_raw_mask: np.ndarray,
    raw_to_tok: dict[int, int],
    tok_mu: np.ndarray,
    tok_std: np.ndarray,
    device: torch.device,
    n_sub_ctx: int = 4,
    batch_size: int = 1024,
) -> np.ndarray:
    """Replace missing-feature token slots with in-distribution JEPA predictor imputations.

    Because `TabularJEPAPredictor` covers ALL `D` feature tokens (`n_reg .. n_reg + D - 1`),
    every missing column is cleanly predicted using `<= 40%` context/target chunks drawn
    strictly from observed tokens (matching pretraining's `[0.15, 0.40]` window).
    """
    ctx_enc.eval().to(device)
    tgt_enc.eval().to(device)
    predictor.eval().to(device)

    N, D = X_jepa_imp.shape
    n_reg = ctx_enc.n_reg_tokens
    T = ctx_enc.n_tokens
    d_model = ctx_enc.d_model

    base_emb = extract_embeddings(tgt_enc, X_jepa_imp, device=device, batch_size=batch_size)
    if not miss_raw_mask.any():
        return base_emb

    out_emb = base_emb.copy()
    tok_miss = np.zeros((N, T), dtype=bool)
    for raw_c in range(D):
        tok_miss[:, raw_to_tok[raw_c]] = miss_raw_mask[:, raw_c]
    # [REG] tokens are never missing
    tok_miss[:, :n_reg] = False

    max_ctx_len = max(n_reg + 1, round(0.40 * D) + n_reg)
    max_trgt_len = max(1, round(0.40 * D))
    tok_mu_d = torch.from_numpy(tok_mu).float().to(device)
    tok_std_d = torch.from_numpy(tok_std).float().to(device)

    k_counts = tok_miss.sum(axis=1)
    for k in np.unique(k_counts):
        if k == 0 or k >= D:
            continue
        row_ids = np.where(k_counts == k)[0]
        for st in range(0, len(row_ids), batch_size):
            rb = row_ids[st : st + batch_size]
            B = len(rb)
            xb = torch.from_numpy(np.ascontiguousarray(X_jepa_imp[rb], dtype=np.float32)).to(device)
            mm = tok_miss[rb]

            vis_idx = torch.from_numpy(np.stack([np.where(~mm[i])[0] for i in range(B)], axis=0)).long().to(device)
            miss_idx = torch.from_numpy(np.stack([np.where(mm[i])[0] for i in range(B)], axis=0)).long().to(device)
            V = vis_idx.size(1)

            if V <= max_ctx_len:
                sub_ctx_list = [vis_idx]
            else:
                n_obs_feat = V - n_reg
                n_take = max(1, max_ctx_len - n_reg)
                sub_ctx_list = []
                reg_prefix = list(range(n_reg))
                for c_i in range(n_sub_ctx):
                    offset = int((c_i * n_obs_feat) // n_sub_ctx)
                    sel_pos = reg_prefix + [n_reg + ((offset + j) % n_obs_feat) for j in range(n_take)]
                    sel_t = torch.tensor(sel_pos, device=device, dtype=torch.long)
                    sub_ctx_list.append(vis_idx[:, sel_t])

            miss_chunks = [miss_idx[:, c : c + max_trgt_len] for c in range(0, int(k), max_trgt_len)]

            acc = torch.zeros(B, int(k), d_model, device=device, dtype=torch.float32)
            for sv in sub_ctx_list:
                zc = ctx_enc(xb, masks=[sv]).float()
                preds_c = [
                    F.layer_norm(predictor(zc, [sv], [mc]).float(), (d_model,))
                    for mc in miss_chunks
                ]
                acc += torch.cat(preds_c, dim=1)

            z_pred_ln = F.layer_norm(acc / len(sub_ctx_list), (d_model,))
            z_miss = z_pred_ln * tok_std_d[miss_idx] + tok_mu_d[miss_idx]

            assembled = torch.from_numpy(base_emb[rb]).to(device)
            assembled.scatter_(1, miss_idx.unsqueeze(-1).expand(-1, -1, d_model), z_miss)
            out_emb[rb] = assembled.cpu().numpy()

    return out_emb


class JEPALocOODDetector:
    """Zero-label OOD / corruption detector using multi-split JEPA latent prediction error."""

    def __init__(self, n_splits: int = 10, seed: int = 42) -> None:
        self.n_splits = int(n_splits)
        self.seed = int(seed)
        self.splits_: list[tuple[np.ndarray, np.ndarray]] = []
        self.cal_median_: float = 0.0
        self.cal_mad_: float = 1.0
        self.is_fitted_: bool = False

    def _build_splits(self, n_features: int, n_reg_tokens: int) -> list[tuple[np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(self.seed)
        feat_tokens = np.arange(n_reg_tokens, n_reg_tokens + n_features, dtype=np.int64)
        n_tgt = max(1, min(n_features - 1, int(round(0.32 * n_features))))
        n_ctx = max(1, min(n_features - n_tgt, int(round(0.35 * n_features))))
        reg_prefix = np.arange(n_reg_tokens, dtype=np.int64)
        splits = []
        for _ in range(self.n_splits):
            perm = rng.permutation(feat_tokens)
            tgt_pos = np.sort(perm[:n_tgt])
            ctx_pos = np.sort(np.concatenate([reg_prefix, perm[n_tgt : n_tgt + n_ctx]]))
            splits.append((ctx_pos, tgt_pos))
        return splits

    @torch.inference_mode()
    def _raw_scores(
        self,
        ctx_enc: TabularJEPAEncoder,
        tgt_enc: TabularJEPAEncoder,
        predictor: TabularJEPAPredictor,
        X_jepa: np.ndarray,
        device: torch.device,
        batch_size: int = 1024,
    ) -> np.ndarray:
        ctx_enc.eval().to(device)
        tgt_enc.eval().to(device)
        predictor.eval().to(device)
        d_model = ctx_enc.d_model
        N = len(X_jepa)
        scores = np.zeros(N, dtype=np.float64)

        for st in range(0, N, batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(X_jepa[st : st + batch_size], dtype=np.float32)).to(device)
            B = len(xb)
            h_tgt_ln = F.layer_norm(tgt_enc(xb).float(), (d_model,))
            row_err = torch.zeros(B, device=device, dtype=torch.float32)
            for ctx_pos, tgt_pos in self.splits_:
                m_enc = torch.from_numpy(ctx_pos).to(device).unsqueeze(0).expand(B, -1)
                m_prd = torch.from_numpy(tgt_pos).to(device).unsqueeze(0).expand(B, -1)
                z_ctx = ctx_enc(xb, masks=[m_enc]).float()
                h_true = gather_tokens(h_tgt_ln, [m_prd])
                if isinstance(predictor, VarTJEPAPredictor):
                    mu_h, lv_h, _ = predictor.forward_variational(z_ctx, [m_enc], [m_prd])
                    nll = 0.5 * (
                        (h_true - mu_h.float()).square() * torch.exp(-lv_h.float())
                        + lv_h.float()
                    )
                    row_err += nll.mean(dim=(1, 2))
                else:
                    z_pred = predictor(z_ctx, [m_enc], [m_prd]).float()
                    row_err += (z_pred - h_true).abs().mean(dim=(1, 2))
            scores[st : st + B] = (row_err / len(self.splits_)).cpu().numpy()
        return scores

    def fit(
        self,
        ctx_enc: TabularJEPAEncoder,
        tgt_enc: TabularJEPAEncoder,
        predictor: TabularJEPAPredictor,
        X_train_jepa: np.ndarray,
        device: torch.device,
        max_cal_samples: int = 4000,
    ) -> "JEPALocOODDetector":
        self.splits_ = self._build_splits(ctx_enc.n_features, ctx_enc.n_reg_tokens)
        rng = np.random.default_rng(self.seed)
        if len(X_train_jepa) > max_cal_samples:
            cal_x = X_train_jepa[rng.choice(len(X_train_jepa), max_cal_samples, replace=False)]
        else:
            cal_x = X_train_jepa
        s = self._raw_scores(ctx_enc, tgt_enc, predictor, cal_x, device)
        self.cal_median_ = float(np.median(s))
        self.cal_mad_ = float(np.median(np.abs(s - self.cal_median_))) + 1e-6
        self.is_fitted_ = True
        return self

    def score(
        self,
        ctx_enc: TabularJEPAEncoder,
        tgt_enc: TabularJEPAEncoder,
        predictor: TabularJEPAPredictor,
        X_jepa: np.ndarray,
        device: torch.device,
        two_sided: bool = False,
    ) -> np.ndarray:
        if not self.is_fitted_:
            self.splits_ = self._build_splits(ctx_enc.n_features, ctx_enc.n_reg_tokens)
        raw = self._raw_scores(ctx_enc, tgt_enc, predictor, X_jepa, device)
        if two_sided:
            return np.abs(raw - self.cal_median_) / self.cal_mad_
        return raw

    def state_dict(self) -> dict[str, Any]:
        return {
            "n_splits": self.n_splits,
            "seed": self.seed,
            "splits_": [(c.tolist(), t.tolist()) for c, t in self.splits_],
            "cal_median_": self.cal_median_,
            "cal_mad_": self.cal_mad_,
            "is_fitted_": self.is_fitted_,
        }

    @classmethod
    def from_state_dict(cls, st: dict[str, Any]) -> "JEPALocOODDetector":
        obj = cls(n_splits=st["n_splits"], seed=st["seed"])
        obj.splits_ = [(np.asarray(c, dtype=np.int64), np.asarray(t, dtype=np.int64)) for c, t in st["splits_"]]
        obj.cal_median_ = float(st["cal_median_"])
        obj.cal_mad_ = float(st["cal_mad_"])
        obj.is_fitted_ = bool(st["is_fitted_"])
        return obj


class _SelfSparsifyingProjector(nn.Module):
    def __init__(self, in_dim: int, code_dim: int = 512) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.enc = nn.Linear(in_dim, code_dim)
        self.dec = nn.Linear(code_dim, in_dim)
        self.threshold = nn.Parameter(torch.zeros(code_dim))

    def encode(self, x: torch.Tensor, shift_mu: float = 0.0) -> torch.Tensor:
        return F.relu(self.enc(self.in_norm(x)) - self.threshold - shift_mu)

    def forward(self, x: torch.Tensor, shift_mu: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.encode(x, shift_mu=shift_mu)
        return s, self.dec(s)


class S2SparseIndex:
    """S²-JEPA inspired curvature-paced self-sparsifying tabular embedding & retrieval index."""

    def __init__(
        self,
        code_dim: int = 512,
        target_sparsity: float = 0.92,
        epochs: int = 20,
        seed: int = 42,
    ) -> None:
        self.code_dim = int(code_dim)
        self.target_sparsity = float(target_sparsity)
        self.epochs = int(epochs)
        self.seed = int(seed)

        self.projector_: _SelfSparsifyingProjector | None = None
        self.in_dim_: int = 0
        self.shift_mu_: float = 0.0
        self.z_mean_: np.ndarray | None = None
        self.z_std_: np.ndarray | None = None
        self.gallery_csr_: sp.csr_matrix | None = None
        self.sparsity_: float = 0.0

    @staticmethod
    def _pool_embeddings(emb: np.ndarray) -> np.ndarray:
        return np.concatenate([emb.mean(axis=1), emb.std(axis=1)], axis=1).astype(np.float32)

    def fit(self, emb_gallery: np.ndarray, device: torch.device) -> "S2SparseIndex":
        set_all_seeds(self.seed)
        z = self._pool_embeddings(emb_gallery)
        self.z_mean_ = z.mean(axis=0, keepdims=True).astype(np.float32)
        self.z_std_ = z.std(axis=0, keepdims=True).clip(min=1e-4).astype(np.float32)
        zn = (z - self.z_mean_) / self.z_std_

        self.in_dim_ = int(zn.shape[1])
        proj = _SelfSparsifyingProjector(in_dim=self.in_dim_, code_dim=self.code_dim).to(device)
        opt = torch.optim.AdamW(proj.parameters(), lr=2e-3, weight_decay=1e-4)

        X_gpu = torch.from_numpy(zn).to(device)
        N = len(X_gpu)
        bs = min(512, max(16, N // 4)) if N < 1024 else 512

        shift_mu = 0.0
        prev_loss = None
        prev_prev_loss = None
        warmup_density = 0.5
        lam_l1 = 0.05

        for ep in range(self.epochs):
            proj.train()
            perm = torch.randperm(N, device=device)
            ep_loss, ep_dens, nb = 0.0, 0.0, 0
            for st in range(0, N, bs):
                xb = X_gpu[perm[st : st + bs]]
                if len(xb) < 4:
                    continue
                opt.zero_grad(set_to_none=True)
                s, x_hat = proj(xb, shift_mu=shift_mu)
                rec = F.mse_loss(x_hat, xb)
                m = min(128, len(xb))
                s_n = F.normalize(s[:m], dim=-1, eps=1e-6)
                x_n = F.normalize(xb[:m], dim=-1, eps=1e-6)
                geo = F.mse_loss(s_n @ s_n.T, x_n @ x_n.T)
                loss = rec + 0.5 * geo + lam_l1 * s.abs().mean()
                loss.backward()

                dens = float((s > 0).float().mean().item())
                if ep >= 3:
                    scale_corr = min(4.0, math.sqrt(max(warmup_density, 0.1) / max(dens, 0.02)))
                    for p in proj.enc.parameters():
                        if p.grad is not None:
                            p.grad.mul_(scale_corr)
                opt.step()
                ep_loss += float(rec.item())
                ep_dens += dens
                nb += 1

            avg_loss = ep_loss / max(1, nb)
            avg_dens = ep_dens / max(1, nb)
            if ep == 2:
                warmup_density = avg_dens
            elif ep >= 3:
                cur_sp = 1.0 - avg_dens
                if cur_sp < self.target_sparsity:
                    if prev_loss is not None and prev_prev_loss is not None:
                        curv = abs((avg_loss - prev_loss) - (prev_loss - prev_prev_loss))
                        step_sz = 0.18 if curv < 0.02 else 0.08
                    else:
                        step_sz = 0.12
                    shift_mu += step_sz
                    lam_l1 = min(0.35, lam_l1 * 1.12)
                elif cur_sp > self.target_sparsity + 0.03:
                    shift_mu = max(0.0, shift_mu - 0.05)
            prev_prev_loss = prev_loss
            prev_loss = avg_loss

        proj.eval()
        self.projector_ = proj
        self.shift_mu_ = float(shift_mu)
        S_gal = self.encode(emb_gallery, device=device, as_csr=True, l2_normalize=True)
        assert sp.issparse(S_gal)
        self.gallery_csr_ = S_gal
        self.sparsity_ = float(1.0 - (S_gal.nnz / max(1, S_gal.shape[0] * S_gal.shape[1])))
        return self

    @torch.inference_mode()
    def encode(
        self,
        emb: np.ndarray,
        device: torch.device,
        as_csr: bool = False,
        l2_normalize: bool = False,
    ) -> np.ndarray | sp.csr_matrix:
        if self.projector_ is None or self.z_mean_ is None or self.z_std_ is None:
            raise RuntimeError("S2SparseIndex must be fitted before encode().")
        self.projector_.eval().to(device)
        z = self._pool_embeddings(emb)
        zn = (z - self.z_mean_) / self.z_std_
        chunks = []
        for st in range(0, len(zn), 2048):
            xb = torch.from_numpy(zn[st : st + 2048]).to(device)
            chunks.append(self.projector_.encode(xb, shift_mu=self.shift_mu_).cpu().numpy())
        S = np.concatenate(chunks, axis=0).astype(np.float32)
        if l2_normalize:
            norms = np.linalg.norm(S, axis=1, keepdims=True).clip(min=1e-6)
            S = S / norms
        return sp.csr_matrix(S) if as_csr else S

    def search(
        self, emb_query: np.ndarray, device: torch.device, k: int = 10
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact cosine similarity search returning `(indices [N, k], similarities [N, k])`."""
        if self.gallery_csr_ is None:
            raise RuntimeError("S2SparseIndex gallery is empty. Fit the index first.")
        Q_csr = self.encode(emb_query, device=device, as_csr=True, l2_normalize=True)
        assert sp.issparse(Q_csr)
        k_eff = min(int(k), self.gallery_csr_.shape[0])
        n_q = Q_csr.shape[0]
        all_idx = np.zeros((n_q, k_eff), dtype=np.int64)
        all_sim = np.zeros((n_q, k_eff), dtype=np.float32)

        for st in range(0, n_q, 256):
            sims = (Q_csr[st : st + 256] @ self.gallery_csr_.T).toarray()
            if k_eff < sims.shape[1]:
                part = np.argpartition(-sims, kth=k_eff, axis=1)[:, :k_eff]
                row_ar = np.arange(len(sims))[:, None]
                part_sims = sims[row_ar, part]
                order = np.argsort(-part_sims, axis=1)
                all_idx[st : st + len(sims)] = part[row_ar, order]
                all_sim[st : st + len(sims)] = part_sims[row_ar, order]
            else:
                order = np.argsort(-sims, axis=1)
                row_ar = np.arange(len(sims))[:, None]
                all_idx[st : st + len(sims)] = order
                all_sim[st : st + len(sims)] = sims[row_ar, order]
        return all_idx, all_sim

    def state_dict(self) -> dict[str, Any]:
        return {
            "code_dim": self.code_dim,
            "target_sparsity": self.target_sparsity,
            "epochs": self.epochs,
            "seed": self.seed,
            "in_dim_": self.in_dim_,
            "shift_mu_": self.shift_mu_,
            "z_mean_": self.z_mean_,
            "z_std_": self.z_std_,
            "sparsity_": self.sparsity_,
            "projector_state": (
                {k: v.cpu() for k, v in self.projector_.state_dict().items()}
                if self.projector_ is not None
                else None
            ),
            "gallery_csr": (
                (self.gallery_csr_.data, self.gallery_csr_.indices, self.gallery_csr_.indptr, self.gallery_csr_.shape)
                if self.gallery_csr_ is not None
                else None
            ),
        }

    @classmethod
    def from_state_dict(cls, st: dict[str, Any]) -> "S2SparseIndex":
        obj = cls(
            code_dim=st["code_dim"],
            target_sparsity=st["target_sparsity"],
            epochs=st["epochs"],
            seed=st["seed"],
        )
        obj.in_dim_ = int(st["in_dim_"])
        obj.shift_mu_ = float(st["shift_mu_"])
        obj.z_mean_ = st["z_mean_"]
        obj.z_std_ = st["z_std_"]
        obj.sparsity_ = float(st["sparsity_"])
        if st["projector_state"] is not None:
            proj = _SelfSparsifyingProjector(obj.in_dim_, obj.code_dim)
            proj.load_state_dict(st["projector_state"])
            proj.eval()
            obj.projector_ = proj
        if st["gallery_csr"] is not None:
            data, indices, indptr, shape = st["gallery_csr"]
            obj.gallery_csr_ = sp.csr_matrix((data, indices, indptr), shape=shape)
        return obj


@torch.inference_mode()
def compute_column_diagnostics(
    ctx_enc: TabularJEPAEncoder,
    tgt_enc: TabularJEPAEncoder,
    predictor: TabularJEPAPredictor,
    X_jepa: np.ndarray,
    miss_mask: np.ndarray,
    feature_names: list[str],
    cat_indices: list[int],
    raw_to_tok: dict[int, int],
    device: torch.device,
    importances: np.ndarray | None = None,
    n_splits: int = 8,
    max_samples: int = 2048,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Zero-label per-column JEPA structural predictability diagnostics (+ importance if fitted)."""
    ctx_enc.eval().to(device)
    tgt_enc.eval().to(device)
    predictor.eval().to(device)

    N, D = X_jepa.shape
    n_reg = ctx_enc.n_reg_tokens
    d_model = ctx_enc.d_model

    rng = np.random.default_rng(seed)
    if N > max_samples:
        sel = rng.choice(N, size=max_samples, replace=False)
        X_sub = X_jepa[sel]
        M_sub = miss_mask[sel]
    else:
        X_sub = X_jepa
        M_sub = miss_mask

    tok_to_raw = {tok: raw for raw, tok in raw_to_tok.items()}
    feat_tokens = np.arange(n_reg, n_reg + D, dtype=np.int64)
    n_tgt = max(1, min(D - 1, int(round(0.30 * D))))
    n_ctx = max(1, min(D - n_tgt, int(round(0.35 * D))))
    reg_prefix = np.arange(n_reg, dtype=np.int64)

    # Guarantee every feature column is targeted at least once across balanced partitions
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for s_i in range(max(n_splits, int(math.ceil(D / max(1, n_tgt))))):
        perm = rng.permutation(feat_tokens)
        # Ensure round-robin coverage on early splits
        if s_i * n_tgt < D:
            st_c = (s_i * n_tgt) % D
            tgt_pos = np.array([feat_tokens[(st_c + k) % D] for k in range(n_tgt)], dtype=np.int64)
            rem = np.setdiff1d(feat_tokens, tgt_pos, assume_unique=True)
            ctx_feat = rng.choice(rem, size=min(n_ctx, len(rem)), replace=False)
            tgt_pos = np.sort(tgt_pos)
            ctx_pos = np.sort(np.concatenate([reg_prefix, ctx_feat]))
        else:
            tgt_pos = np.sort(perm[:n_tgt])
            ctx_pos = np.sort(np.concatenate([reg_prefix, perm[n_tgt : n_tgt + n_ctx]]))
        splits.append((ctx_pos, tgt_pos))

    col_err_sum = np.zeros(D, dtype=np.float64)
    col_err_cnt = np.zeros(D, dtype=np.float64)

    for st in range(0, len(X_sub), 1024):
        xb = torch.from_numpy(np.ascontiguousarray(X_sub[st : st + 1024], dtype=np.float32)).to(device)
        B = len(xb)
        h_tgt_ln = F.layer_norm(tgt_enc(xb).float(), (d_model,))
        for ctx_pos, tgt_pos in splits:
            m_enc = torch.from_numpy(ctx_pos).to(device).unsqueeze(0).expand(B, -1)
            m_prd = torch.from_numpy(tgt_pos).to(device).unsqueeze(0).expand(B, -1)
            z_ctx = ctx_enc(xb, masks=[m_enc]).float()
            z_pred = predictor(z_ctx, [m_enc], [m_prd]).float()
            h_true = gather_tokens(h_tgt_ln, [m_prd])
            # Per-token mean L1 error averaged across batch: shape [len(tgt_pos)]
            per_tok = (z_pred - h_true).abs().mean(dim=(0, 2)).cpu().numpy()
            for local_i, tok_id in enumerate(tgt_pos):
                raw_c = tok_to_raw[int(tok_id)]
                col_err_sum[raw_c] += float(per_tok[local_i]) * B
                col_err_cnt[raw_c] += float(B)

    cat_set = set(cat_indices)
    rows: list[dict[str, Any]] = []
    for c in range(D):
        err = float(col_err_sum[c] / max(1.0, col_err_cnt[c]))
        row: dict[str, Any] = {
            "col_idx": c,
            "column": feature_names[c] if c < len(feature_names) else f"f{c}",
            "dtype": "categorical" if c in cat_set else "numeric",
            "missing_rate": float(M_sub[:, c].mean()) if len(M_sub) > 0 else 0.0,
            "jepa_pred_error": err,
            "predictability": float(1.0 / (1.0 + err)),
        }
        if importances is not None and c < len(importances):
            row["importance"] = float(importances[c])
        rows.append(row)
    return rows


# =============================================================================
# Post-hoc Calibration (Temperature Scaling) & Split Conformal Prediction
# =============================================================================


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (lower is better)."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += (float(m.sum()) / float(n)) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return float(ece)


def fit_temperature_scaling(probs_val: np.ndarray, y_val: np.ndarray) -> float:
    """Fit optimal temperature `T > 0` minimizing validation NLL on probability predictions."""
    if len(y_val) < 8:
        return 1.0
    p = np.clip(probs_val.astype(np.float64), 1e-7, 1.0 - 1e-7)
    logits = np.log(p)
    y_i = y_val.astype(np.int64)

    def _nll(log_t: float) -> float:
        t = math.exp(log_t)
        s = logits / t
        s = s - s.max(axis=1, keepdims=True)
        ls = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
        return float(-ls[np.arange(len(y_i)), y_i].mean())

    res = minimize_scalar(_nll, bounds=(-2.5, 2.5), method="bounded")
    return float(math.exp(float(res.x)))


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply post-hoc temperature scaling to probability array `[N, C]`."""
    if abs(float(temperature) - 1.0) < 1e-6:
        return probs.astype(np.float32, copy=False)
    p = np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7)
    s = np.log(p) / max(1e-4, float(temperature))
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split conformal quantile at miscoverage level `alpha`."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n = len(scores)
    if n == 0:
        return 0.0
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / float(n))
    return float(np.quantile(scores, level, method="higher"))


def compute_conformal_reg_scores(
    y_val: np.ndarray, y_hat_val: np.ndarray, std_val: np.ndarray | None = None
) -> np.ndarray:
    """Nonconformity scores `|y - y_hat| / std` (adaptive) or `|y - y_hat|`."""
    res = np.abs(y_val.astype(np.float64) - y_hat_val.astype(np.float64))
    if std_val is not None:
        return (res / np.maximum(std_val.astype(np.float64), 1e-4)).astype(np.float32)
    return res.astype(np.float32)


def compute_conformal_cls_scores(probs_val: np.ndarray, y_val: np.ndarray) -> np.ndarray:
    """LAC (Least Ambiguous Classifier) nonconformity scores `1 - p(y_true)`."""
    y_i = y_val.astype(np.int64)
    p_true = probs_val[np.arange(len(y_i)), y_i]
    return (1.0 - p_true).astype(np.float32)


def adapt_jepa_tta(
    encoder: TabularJEPAEncoder,
    predictor: TabularJEPAPredictor,
    X_shift_model: np.ndarray,
    tok_mu_src: np.ndarray,
    tok_std_src: np.ndarray,
    device: torch.device,
    *,
    steps: int = 40,
    lr: float = 5e-4,
    batch_size: int = 256,
    scope: str = "early",
    jepa_weight: float = 1.0,
    align_weight: float = 1.0,
    anchor_weight: float = 0.05,
    sigreg_weight: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Unsupervised JEPA Test-Time Adaptation (TTA) for calibration/sensor drift (zero shifted labels).

    Adapts `encoder` parameters (default `scope="early"`: tokenizer + all LayerNorms) while keeping
    the source `predictor` and downstream head frozen, minimizing:
      1. Frozen-predictor JEPA cross-column consistency (restores source feature relations),
      2. Source-manifold latent token moment alignment `(tok_mu_src, tok_std_src)` (re-centers
         shifted latents into the frozen readout head's coordinate frame),
      3. Small `SIGReg` anti-collapse guard (inside `no_dropout`),
      4. L2 anchor to pre-adaptation weights `theta_0` (prevents runaway drift).

    Note: Intended for measurement/calibration/sensor covariate drift where `P(y | z)` stays
    invariant — not for subpopulation or label-shift extrapolation.
    """
    n_samples = len(X_shift_model)
    if n_samples < 4 or steps <= 0:
        return {"steps": 0.0, "jepa_loss_start": 0.0, "jepa_loss_end": 0.0, "align_loss_end": 0.0}

    set_all_seeds(seed)
    encoder.to(device).train()
    predictor.to(device).eval()

    saved_pred_req = [p.requires_grad for p in predictor.parameters()]
    for p in predictor.parameters():
        p.requires_grad_(False)

    saved_enc_req = [p.requires_grad for p in encoder.parameters()]
    adapt_params: list[nn.Parameter] = []
    if scope == "ln":
        for p in encoder.parameters():
            p.requires_grad_(False)
        for sub in encoder.modules():
            if isinstance(sub, nn.LayerNorm):
                for p in sub.parameters():
                    p.requires_grad_(True)
                    adapt_params.append(p)
    elif scope == "early":
        for p in encoder.parameters():
            p.requires_grad_(False)
        for p in encoder.tokenizer.parameters():
            p.requires_grad_(True)
            adapt_params.append(p)
        for sub in encoder.modules():
            if isinstance(sub, nn.LayerNorm):
                for p in sub.parameters():
                    if not p.requires_grad:
                        p.requires_grad_(True)
                        adapt_params.append(p)
    elif scope == "all":
        for p in encoder.parameters():
            p.requires_grad_(True)
            adapt_params.append(p)
    else:
        raise ValueError(f"Unknown TTA scope {scope!r}. Choose 'early', 'ln', or 'all'.")

    if not adapt_params:
        for p, r in zip(encoder.parameters(), saved_enc_req):
            p.requires_grad_(r)
        for p, r in zip(predictor.parameters(), saved_pred_req):
            p.requires_grad_(r)
        encoder.eval()
        return {"steps": 0.0, "jepa_loss_start": 0.0, "jepa_loss_end": 0.0, "align_loss_end": 0.0}

    anchor_ref = [p.detach().clone() for p in adapt_params]
    opt = torch.optim.AdamW(adapt_params, lr=float(lr), weight_decay=0.0)

    X_t = torch.from_numpy(np.ascontiguousarray(X_shift_model, dtype=np.float32)).to(device)
    mu_src = torch.from_numpy(np.ascontiguousarray(tok_mu_src, dtype=np.float32)).to(device)
    std_src = (
        torch.from_numpy(np.ascontiguousarray(tok_std_src, dtype=np.float32))
        .to(device)
        .clamp_min(1e-4)
    )

    D = encoder.n_features
    n_reg = encoder.n_reg_tokens
    d_model = encoder.d_model
    min_ctx = max(1, round(D * 0.15))
    max_ctx = max(min_ctx, round(D * 0.40))
    min_trgt = max(1, round(D * 0.15))
    max_trgt = max(min_trgt, round(D * 0.40))
    eff_bs = min(int(batch_size), n_samples)

    sigreg = SIGRegRegularizer(num_proj=128, weight=1.0).to(device) if sigreg_weight > 0.0 else None
    g_idx = torch.Generator(device=device).manual_seed(seed)
    g_mask = torch.Generator(device=device).manual_seed(seed + 10_000)

    jepa_start = 0.0
    jepa_end = 0.0
    align_end = 0.0

    try:
        for st_i in range(int(steps)):
            idx = (
                torch.arange(n_samples, device=device)
                if eff_bs == n_samples
                else torch.randint(0, n_samples, (eff_bs,), device=device, generator=g_idx)
            )
            xb = X_t[idx]

            with no_dropout(encoder):
                z_full = encoder(xb, masks=None).float()

                if align_weight > 0.0:
                    b_mu = z_full.mean(dim=0)
                    b_std = z_full.std(dim=0, unbiased=False).clamp_min(1e-4)
                    align_loss = (
                        (b_mu - mu_src).square().mean() + (b_std - std_src).square().mean()
                    )
                else:
                    align_loss = torch.zeros((), device=device, dtype=torch.float32)

                if jepa_weight > 0.0 and D >= 2:
                    masks_enc, masks_pred = sample_feature_masks_gpu(
                        batch_size=len(xb),
                        n_features=D,
                        min_ctx=min_ctx,
                        max_ctx=max_ctx,
                        min_trgt=min_trgt,
                        max_trgt=max_trgt,
                        num_preds=2,
                        device=device,
                        rng=g_mask,
                        n_reg_tokens=n_reg,
                    )
                    z_ctx = encoder(xb, masks=masks_enc)
                    h_tgt = F.layer_norm(z_full.detach(), (d_model,))
                    h_tgt_hid = gather_tokens(h_tgt, masks_pred)
                    if isinstance(predictor, VarTJEPAPredictor):
                        mu_hid, logvar_hid, _ = predictor.forward_variational(
                            z_ctx, masks_enc, masks_pred
                        )
                        sq_err = (mu_hid.float() - h_tgt_hid).square()
                        var_p = logvar_hid.float().exp()
                        jepa_loss = (0.5 * (sq_err / var_p + logvar_hid.float())).mean()
                    else:
                        z_pred = predictor(z_ctx, masks_enc, masks_pred)
                        jepa_loss = (z_pred.float() - h_tgt_hid).abs().mean()
                else:
                    jepa_loss = torch.zeros((), device=device, dtype=torch.float32)

                reg_loss = sigreg(z_full) if sigreg is not None else torch.zeros((), device=device)

            if anchor_weight > 0.0:
                anchor_loss = sum(
                    (p - p0).square().mean() for p, p0 in zip(adapt_params, anchor_ref)
                ) / float(len(adapt_params))
            else:
                anchor_loss = torch.zeros((), device=device, dtype=torch.float32)

            total_loss = (
                float(jepa_weight) * jepa_loss
                + float(align_weight) * align_loss
                + float(sigreg_weight) * reg_loss
                + float(anchor_weight) * anchor_loss
            )
            if not torch.isfinite(total_loss):
                break

            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(adapt_params, 1.0)
            opt.step()

            jv = float(jepa_loss.detach().item())
            if st_i == 0:
                jepa_start = jv
            jepa_end = jv
            align_end = float(align_loss.detach().item())
    finally:
        for p, r in zip(encoder.parameters(), saved_enc_req):
            p.requires_grad_(r)
        for p, r in zip(predictor.parameters(), saved_pred_req):
            p.requires_grad_(r)
        encoder.eval()
        predictor.eval()

    return {
        "steps": float(steps),
        "jepa_loss_start": jepa_start,
        "jepa_loss_end": jepa_end,
        "align_loss_end": align_end,
    }

