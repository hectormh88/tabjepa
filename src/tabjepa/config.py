"""Dataset profiling, configuration dataclasses, and empirical `auto` rule resolver."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class DatasetProfile:
    """Unsupervised structural statistics of a tabular dataset used by `preset='auto'`."""

    n_samples: int
    n_features: int
    n_num: int
    n_cat: int
    zero_fraction: float  # fraction of near-zero entries across numerical columns
    missing_fraction: float  # fraction of NaN entries at fit time
    task_type: str  # "binary", "multiclass", "regression"
    n_classes: int

    def td_ratio(self, d_model: int, n_reg_tokens: int = 1) -> float:
        """Token-to-dimension ratio T / d_model governing visible-supervision stability."""
        return float(self.n_features + n_reg_tokens) / float(max(1, d_model))


@dataclass
class ResolvedConfig:
    """Concrete, fully-resolved hyperparameters selected for training and inference."""

    # Encoder & Predictor architecture
    d_model: int = 128
    n_layers: int = 8
    n_heads: int = 4
    dim_feedforward: int = 512
    dropout: float = 0.005
    n_reg_tokens: int = 1

    # v0.2 Nonlinear numerical embeddings (`linear`, `ple`, `plr`)
    num_embedding: str = "linear"
    ple_n_bins: int = 32
    plr_n_frequencies: int = 16
    plr_freq_sigma: float = 0.1

    pred_dim: int = 64
    pred_layers: int = 4
    pred_heads: int = 4
    pred_ff_dim: int = 256
    pred_dropout: float = 0.005

    # Masking schedule & non-BN regularization hygiene (v0.4)
    mask_min_ctx_share: float = 0.15
    mask_max_ctx_share: float = 0.40
    mask_min_trgt_share: float = 0.15
    mask_max_trgt_share: float = 0.40
    mask_num_preds: int = 4
    mask_strategy: str = "uniform"  # "uniform" or "corr_block" (opt-in for wide collinear tables)
    corr_block_size: int = 3
    corr_block_prob: float = 0.75
    use_no_dropout_reg: bool = True  # disable dropout during unmasked SADL/SIGReg pass (SADL#16)

    # Pretraining optimization
    pretrain_epochs: int = 30
    pretrain_warmup: int = 3
    pretrain_lr: float = 5e-4
    batch_size: int = 512
    ema_start: float = 0.996
    ema_end: float = 1.0
    grad_clip_value: float = 1.0
    use_amp_bf16: bool = True

    # Anti-collapse (`sigreg`, `sadl`, `sadl_sigreg`, `visreg`, `none`)
    anti_collapse: str = "sigreg"
    sadl_demand_weight: float = 0.2
    sadl_supply_weight: float = 0.05
    sadl_num_proj: int = 256
    sadl_visreg_eps: float = 1e-12
    sadl_full_batch_size: int = 256
    sigreg_weight: float = 0.5
    sigreg_num_proj: int = 256

    # Objective (`ln_l1`, `mse`, `variational` [Var-T-JEPA])
    target_loss: str = "ln_l1"
    visible_weight: float = 0.0  # 0.5 when T/d <= 0.25, else 0.0

    # Modular feature-suppression mitigation (`none`, `care`, `diff_mask`, `cib`, `anchor`, `care_diff`)
    feature_suppression: str = "none"
    care_weight: float = 0.1
    diff_mask_alpha: float = 0.5
    diff_mask_ema: float = 0.95
    cib_beta: float = 0.10
    cib_target_rate: float = 0.75
    anchor_weight: float = 0.25

    # Downstream readout (v0.2 TabM + HL-Gauss + legacy MLP + Hybrid XGB)
    readout: str = "auto"
    tabm_k: int = 16
    tabm_layers: int = 3
    tabm_lr: float = 2e-3
    tabm_weight_decay: float = 3e-4
    regression_loss: str = "hl_gauss"  # "hl_gauss" or "mse"
    hl_gauss_bins: int = 51
    hl_gauss_sigma_ratio: float = 0.75
    calibrate: bool = True

    mlp_hidden: int = 256
    mlp_layers: int = 4
    mlp_dropout: float = 0.1
    mlp_lr: float = 1e-3
    mlp_weight_decay: float = 1e-4
    mlp_max_epochs: int = 80
    mlp_patience: int = 12
    lp_epochs: int = 30
    lp_patience: int = 8
    ft_epochs: int = 35
    ft_patience: int = 8
    ft_enc_lr: float = 5e-5
    ft_head_lr: float = 4e-4

    # Missing-aware supervised training (`readout="masked_tabm" | "masked_tabm_gentle" | "masked_auto" | "masked_blend"`)
    masked_prob: float = 0.5  # share of training rows that lose columns in each batch
    masked_max_rate: float = 0.7  # those rows lose a U(0, max_rate) share of their columns
    masked_val_rate: float = 0.4  # missing rate of the masked half of the early-stopping loss
    masked_epochs: int = 40
    masked_patience: int = 7
    masked_min_steps: int = 1500  # small tables train for more (shorter) epochs to reach this many steps
    masked_enc_lr: float = 4e-4
    masked_head_lr: float = 1e-3
    masked_gentle_enc_lr: float = 5e-5  # `masked_tabm_gentle`: stay close to the pretrained encoder
    masked_gentle_head_lr: float = 8e-3
    masked_ema_decay: float = 0.998

    # Joint semi-supervised JEPA co-training (v0.4, `readout="joint_jepa" | "joint_jepa_skip" | "joint_jepa_auto"`)
    jepa_cotrain_weight: float = 0.15
    jepa_cotrain_reg_weight: float = 0.10
    jepa_cotrain_enc_lr: float = 1.5e-4
    jepa_cotrain_pred_lr: float = 3e-4
    jepa_cotrain_head_lr: float = 3e-3
    jepa_cotrain_num_preds: int = 2

    # Superpowers
    missing_strategy: str = "auto"  # "auto", "latent", "median"
    ood_n_splits: int = 10
    sparse_code_dim: int = 512
    sparse_target_sparsity: float = 0.92
    sparse_epochs: int = 20

    # Reproducibility, scalability & precision parity
    tf32_matmul_precision: str = "high"
    vram_stream_threshold_mb: float = 256.0
    rationale: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def profile_dataset(
    X_num: np.ndarray | None,
    n_samples: int,
    n_features: int,
    n_cat: int,
    missing_fraction: float,
    task_type: str,
    n_classes: int,
) -> DatasetProfile:
    n_num = 0 if X_num is None else int(X_num.shape[1])
    if X_num is not None and X_num.size > 0:
        finite = X_num[np.isfinite(X_num)]
        zero_frac = float((np.abs(finite) < 1e-6).mean()) if finite.size > 0 else 0.0
    else:
        zero_frac = 0.0
    return DatasetProfile(
        n_samples=int(n_samples),
        n_features=int(n_features),
        n_num=n_num,
        n_cat=int(n_cat),
        zero_fraction=zero_frac,
        missing_fraction=float(missing_fraction),
        task_type=task_type,
        n_classes=int(n_classes),
    )


def resolve_config(
    profile: DatasetProfile,
    *,
    preset: str = "auto",
    encoder_size: str = "auto",
    num_embedding: str = "auto",
    anti_collapse: str = "auto",
    mask_strategy: str = "uniform",
    use_no_dropout_reg: bool = True,
    target_loss: str = "ln_l1",
    visible_weight: str | float = "auto",
    feature_suppression: str = "auto",
    readout: str = "auto",
    jepa_cotrain_weight: float = 0.15,
    regression_loss: str = "auto",
    tabm_k: str | int = "auto",
    calibrate: bool = True,
    missing_strategy: str = "auto",
    pretrain_epochs: int | None = None,
    batch_size: int | None = None,
    pretrain_lr: float | None = None,
    sadl_demand_weight: float = 0.2,
    sadl_supply_weight: float = 0.05,
    sigreg_weight: float = 0.5,
    mlp_hidden: int | None = None,
    use_amp_bf16: bool = True,
    vram_stream_threshold_mb: float = 256.0,
) -> ResolvedConfig:
    """Resolve user-provided knobs and empirical `auto` rules into a concrete config."""
    cfg = ResolvedConfig()
    notes: list[str] = []

    # 1) Encoder size ("tiny" 67K vs "base" 1.8M)
    eff_size = encoder_size
    if eff_size == "auto":
        if preset == "fast" or (profile.n_samples < 3_000 and profile.n_features <= 24):
            eff_size = "tiny"
            notes.append(
                f"encoder_size='tiny' (d=32, L=4) selected for fast training / compact dataset "
                f"(N={profile.n_samples}, D={profile.n_features})."
            )
        else:
            eff_size = "base"
            notes.append(
                f"encoder_size='base' (d=128, L=8) selected for N={profile.n_samples}, D={profile.n_features}."
            )
    if eff_size == "tiny":
        cfg.d_model = 32
        cfg.n_layers = 4
        cfg.n_heads = 2
        cfg.dim_feedforward = 128
        cfg.pred_dim = 32
        cfg.pred_layers = 2
        cfg.pred_heads = 2
        cfg.pred_ff_dim = 128
    elif eff_size == "base":
        cfg.d_model = 128
        cfg.n_layers = 8
        cfg.n_heads = 4
        cfg.dim_feedforward = 512
        cfg.pred_dim = 64
        cfg.pred_layers = 4
        cfg.pred_heads = 4
        cfg.pred_ff_dim = 256
    else:
        raise ValueError(f"encoder_size must be 'auto', 'tiny', or 'base', got {encoder_size!r}")

    td = profile.td_ratio(cfg.d_model, cfg.n_reg_tokens)

    # 2) Nonlinear numerical tokenizer (`ple` vs `plr` vs `linear`)
    cfg.ple_n_bins = 16 if profile.n_num > 64 else 32
    if num_embedding == "auto":
        if profile.n_num == 0:
            cfg.num_embedding = "linear"
            notes.append("num_embedding='linear' selected (no numerical columns).")
        elif profile.n_samples < 1_000:
            cfg.num_embedding = "linear"
            notes.append(
                f"num_embedding='linear' selected for small dataset (N={profile.n_samples} < 1000) "
                "to avoid quantile-bin over-parameterization."
            )
        elif profile.n_features > 16 and profile.task_type != "regression" and profile.n_num >= 8:
            cfg.num_embedding = "plr"
            notes.append(
                f"num_embedding='plr' (Quantile-Normal + Periodic Fourier) selected for wider "
                f"classification manifold (D={profile.n_features}, n_num={profile.n_num})."
            )
        else:
            cfg.num_embedding = "ple"
            notes.append(
                f"num_embedding='ple' (Tail-Aware Piecewise Linear, {cfg.ple_n_bins} bins) selected "
                f"for compact/regression table (D={profile.n_features}, task={profile.task_type})."
            )
    elif num_embedding in ("linear", "ple", "plr"):
        cfg.num_embedding = num_embedding
        notes.append(f"num_embedding='{num_embedding}' set explicitly by user.")
    else:
        raise ValueError(
            f"num_embedding must be 'auto', 'ple', 'plr', or 'linear', got {num_embedding!r}"
        )

    # 3) Batch size & pretraining epochs scaled smoothly to dataset size & preset
    if batch_size is not None:
        cfg.batch_size = int(batch_size)
    else:
        if profile.n_samples < 512:
            cfg.batch_size = max(16, min(64, profile.n_samples // 4))
        elif profile.n_samples < 5_000:
            cfg.batch_size = 128
        elif profile.n_samples < 25_000:
            cfg.batch_size = 256
        else:
            cfg.batch_size = 512

    if pretrain_epochs is not None:
        cfg.pretrain_epochs = int(pretrain_epochs)
    else:
        if preset == "fast":
            cfg.pretrain_epochs = 12 if profile.n_samples >= 20_000 else 20
        elif preset == "accurate":
            cfg.pretrain_epochs = 40 if profile.n_features <= 40 else 30
        else:  # "auto" or "balanced"
            if profile.n_features >= 100:
                cfg.pretrain_epochs = 20
            elif profile.n_samples < 25_000:
                cfg.pretrain_epochs = 40
            else:
                cfg.pretrain_epochs = 30
    cfg.pretrain_warmup = max(1, min(5, cfg.pretrain_epochs // 8))
    if pretrain_lr is not None:
        cfg.pretrain_lr = float(pretrain_lr)

    # 4) Anti-collapse (`sigreg` [LeJEPA + EMA] vs `sadl` vs `sadl_sigreg` vs `visreg` vs `none`)
    if anti_collapse == "auto":
        if profile.task_type == "regression" and profile.n_features <= 16:
            cfg.anti_collapse = "sadl"
            notes.append(
                f"anti_collapse='sadl' selected for compact regression (D={profile.n_features} <= 16)."
            )
        else:
            cfg.anti_collapse = "sigreg"
            notes.append(
                "anti_collapse='sigreg' (LeJEPA SIGReg + EMA, arXiv:2511.08544) selected for "
                "faster pretraining, stronger classification, and sharper OOD geometry."
            )
    elif anti_collapse in ("sigreg", "sadl", "sadl_sigreg", "visreg", "none"):
        cfg.anti_collapse = anti_collapse
        notes.append(f"anti_collapse='{anti_collapse}' set explicitly by user.")
    else:
        raise ValueError(
            f"anti_collapse must be 'auto', 'sigreg', 'sadl', 'sadl_sigreg', 'visreg', or 'none', got {anti_collapse!r}"
        )

    cfg.sadl_demand_weight = float(sadl_demand_weight)
    cfg.sadl_supply_weight = float(sadl_supply_weight)
    cfg.sadl_full_batch_size = min(256, cfg.batch_size)
    cfg.sigreg_weight = float(sigreg_weight)
    if mask_strategy not in ("uniform", "corr_block"):
        raise ValueError(
            f"mask_strategy must be 'uniform' or 'corr_block', got {mask_strategy!r}"
        )
    cfg.mask_strategy = mask_strategy
    if mask_strategy == "corr_block":
        notes.append(
            f"mask_strategy='corr_block' (unsupervised correlation-block masking, size~{cfg.corr_block_size}) enabled."
        )
    cfg.use_no_dropout_reg = bool(use_no_dropout_reg)
    cfg.jepa_cotrain_weight = float(jepa_cotrain_weight)
    if target_loss not in ("ln_l1", "mse", "variational"):
        raise ValueError(
            f"target_loss must be 'ln_l1', 'mse', or 'variational', got {target_loss!r}"
        )
    cfg.target_loss = target_loss
    cfg.use_amp_bf16 = bool(use_amp_bf16)
    cfg.vram_stream_threshold_mb = float(vram_stream_threshold_mb)

    # 5) Phase 2 Empirical T/d <= 0.25 Phase-Transition Law for Visible Supervision (P2B)
    if visible_weight == "auto":
        if td <= 0.25 and target_loss in ("ln_l1", "variational"):
            cfg.visible_weight = 0.5
            notes.append(
                f"visible_weight=0.5 (P2B) enabled because T/d={td:.2f} <= 0.25 with target_loss='{target_loss}'."
            )
        else:
            cfg.visible_weight = 0.0
            notes.append(
                f"visible_weight=0.0 (P2A) selected because T/d={td:.2f} > 0.25 (avoids visible-echo contraction)."
            )
    else:
        cfg.visible_weight = float(visible_weight)
        notes.append(f"visible_weight={cfg.visible_weight} set explicitly by user.")

    # 6) Phase 3 Feature-Suppression Mitigation (`CARE`, `DiffMask`, `CIB`, `Anchor`)
    if feature_suppression == "auto":
        num_frac = float(profile.n_num) / float(max(1, profile.n_features))
        is_dense_numeric = (
            num_frac >= 0.75
            and profile.n_features >= 16
            and td <= 0.30
            and profile.zero_fraction < 0.30
        )
        if is_dense_numeric:
            cfg.feature_suppression = "care"
            notes.append(
                f"feature_suppression='care' (arXiv:2612.16728) enabled for dense numeric table "
                f"(D={profile.n_features}, {num_frac * 100:.0f}% num, T/d={td:.2f}, zero_frac={profile.zero_fraction:.2f})."
            )
        else:
            cfg.feature_suppression = "none"
            notes.append(
                f"feature_suppression='none' (pure P2* backbone) selected for D={profile.n_features}, "
                f"n_cat={profile.n_cat}, zero_frac={profile.zero_fraction:.2f}."
            )
    else:
        cfg.feature_suppression = feature_suppression
        notes.append(f"feature_suppression='{feature_suppression}' set explicitly by user.")

    # 7) Downstream readout (TabM + HL-Gauss + calibration)
    cfg.readout = readout
    cfg.calibrate = bool(calibrate)
    if tabm_k == "auto":
        cfg.tabm_k = 8 if profile.n_classes >= 200 else (8 if preset == "fast" else 16)
    else:
        cfg.tabm_k = max(1, int(tabm_k))

    if regression_loss == "auto":
        cfg.regression_loss = "hl_gauss" if profile.task_type == "regression" else "mse"
        if profile.task_type == "regression":
            notes.append(
                f"regression_loss='hl_gauss' ({cfg.hl_gauss_bins} bins) enabled for bounded NaN resilience, "
                "tighter conformal intervals, and native quantiles."
            )
    elif regression_loss in ("hl_gauss", "mse"):
        cfg.regression_loss = regression_loss
    else:
        raise ValueError(
            f"regression_loss must be 'auto', 'hl_gauss', or 'mse', got {regression_loss!r}"
        )

    if mlp_hidden is not None:
        cfg.mlp_hidden = int(mlp_hidden)
    else:
        cfg.mlp_hidden = 512 if profile.n_classes >= 20 else 256

    if preset == "fast":
        cfg.masked_min_steps = 300
        cfg.mlp_max_epochs = 40
        cfg.lp_epochs = 30 if profile.n_samples < 5_000 else 20
        cfg.lp_patience = 8 if profile.n_samples < 5_000 else 6
        cfg.ft_epochs = 20 if profile.n_samples < 5_000 else 15
    elif profile.n_samples < 5_000:
        cfg.lp_epochs = 45
        cfg.lp_patience = 10

    # 8) Missing-value strategy (latent predictor imputation vs median)
    if missing_strategy == "auto":
        if profile.n_features >= 12 and profile.zero_fraction < 0.35:
            cfg.missing_strategy = "latent"
            notes.append(
                f"missing_strategy='latent' (JEPA predictor imputation) enabled for D={profile.n_features} >= 12."
            )
        else:
            cfg.missing_strategy = "median"
            notes.append(
                f"missing_strategy='median' selected for compact/sparse table "
                f"(D={profile.n_features}, zero_frac={profile.zero_fraction:.2f})."
            )
    else:
        cfg.missing_strategy = missing_strategy
        notes.append(f"missing_strategy='{missing_strategy}' set explicitly by user.")

    cfg.rationale = notes
    return cfg
