"""Scikit-learn / XGBoost-style high-level estimators: TabJEPAClassifier & TabJEPARegressor."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import train_test_split

from tabjepa.architecture import (
    FineTuneTabJEPA,
    TabularJEPAEncoder,
    TabularJEPAPredictor,
    TabularMLP,
)
from tabjepa.config import DatasetProfile, ResolvedConfig, profile_dataset, resolve_config
from tabjepa.preprocess import TabularPreprocessor
from tabjepa.pretrain import extract_embeddings, pretrain_tabjepa
from tabjepa.readout import (
    HybridXGBReadout,
    fit_frozen_mlp,
    fit_hybrid_xgb,
    fit_lp_ft,
)
from tabjepa.superpowers import (
    JEPALocOODDetector,
    S2SparseIndex,
    latent_impute_embeddings,
)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class BaseTabJEPA(BaseEstimator):
    """Base scikit-learn compatible estimator for TabJEPA with XGBoost-style ergonomics."""

    _task_hint: str = "binary"

    def __init__(
        self,
        *,
        preset: str = "auto",
        encoder_size: str = "auto",
        anti_collapse: str = "sadl",
        target_loss: str = "ln_l1",
        visible_weight: str | float = "auto",
        feature_suppression: str = "auto",
        readout: str = "auto",
        include_hybrid_in_auto: bool = False,
        missing_strategy: str = "auto",
        cat_features: list[int | str] | None = None,
        pretrain_epochs: int | None = None,
        batch_size: int | None = None,
        pretrain_lr: float | None = None,
        sadl_demand_weight: float = 0.2,
        sadl_supply_weight: float = 0.05,
        mlp_hidden: int | None = None,
        val_fraction: float = 0.15,
        use_amp_bf16: bool = True,
        device: str = "auto",
        random_state: int = 42,
        verbose: bool = False,
    ) -> None:
        self.preset = preset
        self.encoder_size = encoder_size
        self.anti_collapse = anti_collapse
        self.target_loss = target_loss
        self.visible_weight = visible_weight
        self.feature_suppression = feature_suppression
        self.readout = readout
        self.include_hybrid_in_auto = include_hybrid_in_auto
        self.missing_strategy = missing_strategy
        self.cat_features = cat_features
        self.pretrain_epochs = pretrain_epochs
        self.batch_size = batch_size
        self.pretrain_lr = pretrain_lr
        self.sadl_demand_weight = sadl_demand_weight
        self.sadl_supply_weight = sadl_supply_weight
        self.mlp_hidden = mlp_hidden
        self.val_fraction = val_fraction
        self.use_amp_bf16 = use_amp_bf16
        self.device = device
        self.random_state = random_state
        self.verbose = verbose

    def _split_train_val(
        self, X: Any, y: np.ndarray, eval_set: tuple[Any, Any] | None
    ) -> tuple[Any, np.ndarray, Any, np.ndarray]:
        if eval_set is not None:
            X_va, y_va = eval_set
            return X, np.asarray(y), X_va, np.asarray(y_va)
        y_arr = np.asarray(y)
        n = len(y_arr)
        val_size = max(8, int(round(n * self.val_fraction)))
        val_size = min(val_size, max(2, n // 2))
        strat = None
        if self._task_hint != "regression":
            _, cnts = np.unique(y_arr, return_counts=True)
            if cnts.min() >= 2 and val_size >= len(cnts):
                strat = y_arr
        idx = np.arange(n)
        tr_idx, va_idx = train_test_split(
            idx, test_size=val_size, random_state=self.random_state, stratify=strat
        )
        if hasattr(X, "iloc"):
            return X.iloc[tr_idx], y_arr[tr_idx], X.iloc[va_idx], y_arr[va_idx]
        X_arr = np.asarray(X)
        return X_arr[tr_idx], y_arr[tr_idx], X_arr[va_idx], y_arr[va_idx]

    def _fit_core(
        self,
        X: Any,
        y: Any,
        X_unlabeled: Any | None = None,
        eval_set: tuple[Any, Any] | None = None,
        _override_cfg: dict[str, Any] | None = None,
    ) -> "BaseTabJEPA":
        dev = _resolve_device(self.device)
        self.device_ = dev

        X_tr_obj, y_tr_orig, X_va_obj, y_va_orig = self._split_train_val(X, np.asarray(y), eval_set)

        # Fit leak-free preprocessor strictly on X_train (+ X_unlabeled for feature scaling if provided)
        pre = TabularPreprocessor(cat_features=self.cat_features)
        pre.fit(X_tr_obj, y_tr_orig, task_type=self._task_hint)
        self.preprocessor_ = pre
        self.n_features_in_ = pre.n_features_in_
        if pre.classes_ is not None:
            self.classes_ = pre.classes_

        X_tr_jepa, X_tr_raw, miss_tr = pre.transform(X_tr_obj)
        X_va_jepa, X_va_raw, _ = pre.transform(X_va_obj)
        y_tr = pre.transform_target(y_tr_orig)
        y_va = pre.transform_target(y_va_orig)

        if X_unlabeled is not None:
            X_unlab_jepa, _, miss_unlab = pre.transform(X_unlabeled)
            X_pretrain_jepa = np.concatenate([X_tr_jepa, X_unlab_jepa], axis=0)
            miss_frac = float(
                (miss_tr.sum() + miss_unlab.sum()) / max(1, miss_tr.size + miss_unlab.size)
            )
        else:
            X_pretrain_jepa = X_tr_jepa
            miss_frac = float(miss_tr.mean()) if miss_tr.size > 0 else 0.0

        X_num_slice = (
            X_pretrain_jepa[:, pre.num_indices_] if len(pre.num_indices_) > 0 else None
        )
        n_classes = len(pre.classes_) if pre.classes_ is not None else 1
        prof = profile_dataset(
            X_num=X_num_slice,
            n_samples=len(X_pretrain_jepa),
            n_features=pre.n_features_in_,
            n_cat=len(pre.cat_indices_),
            missing_fraction=miss_frac,
            task_type=pre.task_type_,
            n_classes=n_classes,
        )
        self.profile_: DatasetProfile = prof

        kw = dict(
            preset=self.preset,
            encoder_size=self.encoder_size,
            anti_collapse=self.anti_collapse,
            target_loss=self.target_loss,
            visible_weight=self.visible_weight,
            feature_suppression=self.feature_suppression,
            readout=self.readout,
            missing_strategy=self.missing_strategy,
            pretrain_epochs=self.pretrain_epochs,
            batch_size=self.batch_size,
            pretrain_lr=self.pretrain_lr,
            sadl_demand_weight=self.sadl_demand_weight,
            sadl_supply_weight=self.sadl_supply_weight,
            mlp_hidden=self.mlp_hidden,
            use_amp_bf16=self.use_amp_bf16,
        )
        if _override_cfg:
            kw.update(_override_cfg)
        cfg = resolve_config(prof, **kw)
        self.config_: ResolvedConfig = cfg

        if dev.type == "cuda":
            torch.set_float32_matmul_precision(cfg.tf32_matmul_precision)

        if self.verbose:
            print(self.explain_config(fitted_only=False), flush=True)

        # 1) Self-supervised pretraining on X_train (+ X_unlabeled)
        pt = pretrain_tabjepa(
            X_unlabeled_jepa=X_pretrain_jepa,
            num_indices=pre.num_indices_,
            cardinalities=pre.cardinalities_,
            cfg=cfg,
            seed=self.random_state,
            device=dev,
            verbose=self.verbose,
        )
        self.context_encoder_: TabularJEPAEncoder = pt["context_encoder"]
        self.target_encoder_: TabularJEPAEncoder = pt["target_encoder"]
        self.predictor_: TabularJEPAPredictor = pt["predictor"]
        self.pretrain_history_: list[dict[str, float]] = pt["history"]
        self.pretrain_time_sec_: float = pt["pretrain_time_sec"]

        # 2) Extract clean EMA target_encoder embeddings for readout + latent imputation stats
        emb_tr = extract_embeddings(self.target_encoder_, X_tr_jepa, device=dev)
        emb_va = extract_embeddings(self.target_encoder_, X_va_jepa, device=dev)
        self.tok_mu_: np.ndarray = emb_tr.mean(axis=0).astype(np.float32)
        self.tok_std_: np.ndarray = emb_tr.std(axis=0).clip(min=1e-4).astype(np.float32)
        self._train_emb_cache_ = emb_tr

        # 3) Fit downstream readout (or automatic validation tournament when readout='auto')
        if cfg.readout == "auto":
            candidates = ["frozen_mlp", "lp_ft", "lp_ft_skip"]
            if self.include_hybrid_in_auto:
                try:
                    import xgboost  # noqa: F401

                    candidates.append("hybrid_xgb")
                except ImportError:
                    pass
        else:
            candidates = [cfg.readout]

        leaderboard: dict[str, float] = {}
        best_name = ""
        best_val = float("inf")
        best_obj: Any = None

        for cand in candidates:
            if cand == "frozen_mlp":
                obj, vl = fit_frozen_mlp(
                    emb_tr, y_tr, emb_va, y_va, pre.task_type_, n_classes, cfg, self.random_state, dev
                )
            elif cand == "lp_ft":
                obj, vl = fit_lp_ft(
                    self.target_encoder_,
                    X_tr_jepa,
                    y_tr,
                    X_va_jepa,
                    y_va,
                    pre.task_type_,
                    n_classes,
                    cfg,
                    self.random_state,
                    dev,
                    emb_tr_cached=emb_tr,
                    emb_va_cached=emb_va,
                )
            elif cand == "lp_ft_skip":
                obj, vl = fit_lp_ft(
                    self.target_encoder_,
                    X_tr_jepa,
                    y_tr,
                    X_va_jepa,
                    y_va,
                    pre.task_type_,
                    n_classes,
                    cfg,
                    self.random_state,
                    dev,
                    X_tr_raw=X_tr_raw,
                    X_va_raw=X_va_raw,
                    emb_tr_cached=emb_tr,
                    emb_va_cached=emb_va,
                )
            elif cand == "hybrid_xgb":
                obj, vl = fit_hybrid_xgb(
                    emb_tr,
                    X_tr_raw,
                    y_tr,
                    emb_va,
                    X_va_raw,
                    y_va,
                    pre.task_type_,
                    n_classes,
                    self.random_state,
                    use_gpu=(dev.type == "cuda" and n_classes >= 20),
                )
            else:
                raise ValueError(
                    f"Unknown readout {cand!r}. Choose from 'auto', 'frozen_mlp', 'lp_ft', 'lp_ft_skip', 'hybrid_xgb'."
                )
            leaderboard[cand] = float(vl)
            if self.verbose:
                print(f"  [Readout] {cand:12s} | val_loss={vl:.5f}", flush=True)
            if vl < best_val:
                best_val = vl
                best_name = cand
                best_obj = obj

        self.readout_name_: str = best_name
        self.readout_model_: Any = best_obj
        self.readout_val_loss_: float = float(best_val)
        self.readout_leaderboard_: dict[str, float] = leaderboard

        # 4) Calibrate zero-label JEPA-Loc OOD detector on clean training data (fast)
        self.ood_detector_ = JEPALocOODDetector(
            n_splits=cfg.ood_n_splits, seed=self.random_state
        ).fit(
            self.context_encoder_,
            self.target_encoder_,
            self.predictor_,
            X_pretrain_jepa,
            device=dev,
        )
        self.sparse_index_: S2SparseIndex | None = None
        return self

    def auto_tune(
        self,
        X: Any,
        y: Any,
        *,
        X_unlabeled: Any | None = None,
        eval_set: tuple[Any, Any] | None = None,
        candidates: list[dict[str, Any]] | None = None,
        time_budget_sec: float | None = None,
    ) -> "BaseTabJEPA":
        """Search over curated TabJEPA pretraining configs on validation and retain the winner."""
        if candidates is None:
            candidates = [
                {"feature_suppression": "none"},
                {"feature_suppression": "care"},
                {"feature_suppression": "diff_mask"},
                {"feature_suppression": "cib"},
            ]
        t0 = time.perf_counter()
        best_state: dict[str, Any] | None = None
        best_loss = float("inf")
        tune_log: list[dict[str, Any]] = []

        for idx, ov in enumerate(candidates):
            if idx > 0 and time_budget_sec is not None and (time.perf_counter() - t0) >= time_budget_sec:
                break
            trial = self.__class__(**self.get_params())
            trial._fit_core(X, y, X_unlabeled=X_unlabeled, eval_set=eval_set, _override_cfg=ov)
            vl = trial.readout_val_loss_
            tune_log.append(
                {
                    "candidate": ov,
                    "readout": trial.readout_name_,
                    "val_loss": float(vl),
                }
            )
            if vl < best_loss:
                best_loss = vl
                best_state = {k: v for k, v in trial.__dict__.items() if k.endswith("_")}

        assert best_state is not None
        for k, v in best_state.items():
            setattr(self, k, v)
        self.auto_tune_history_ = tune_log
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "readout_model_"):
            raise RuntimeError(f"{self.__class__.__name__} is not fitted yet. Call fit() first.")

    def _embed_for_inference(
        self, X_jepa: np.ndarray, miss_mask: np.ndarray, encoder: TabularJEPAEncoder
    ) -> np.ndarray:
        if self.device_.type == "cuda":
            torch.set_float32_matmul_precision(self.config_.tf32_matmul_precision)
        use_latent_imp = self.config_.missing_strategy == "latent" and bool(miss_mask.any())
        if use_latent_imp:
            _, raw_to_tok = self.preprocessor_.token_maps(self.config_.n_reg_tokens)
            return latent_impute_embeddings(
                ctx_enc=self.context_encoder_,
                tgt_enc=encoder,
                predictor=self.predictor_,
                X_jepa_imp=X_jepa,
                miss_raw_mask=miss_mask,
                raw_to_tok=raw_to_tok,
                tok_mu=self.tok_mu_,
                tok_std=self.tok_std_,
                device=self.device_,
            )
        return extract_embeddings(encoder, X_jepa, device=self.device_)

    @torch.inference_mode()
    def _predict_raw(self, X: Any) -> np.ndarray:
        self._check_fitted()
        X_jepa, X_raw, miss_mask = self.preprocessor_.transform(X)

        if self.readout_name_ == "hybrid_xgb":
            assert isinstance(self.readout_model_, HybridXGBReadout)
            emb = self._embed_for_inference(X_jepa, miss_mask, self.target_encoder_)
            if self.preprocessor_.task_type_ == "regression":
                return self.readout_model_.predict(emb, X_raw).astype(np.float32)
            return self.readout_model_.predict_proba(emb, X_raw).astype(np.float32)

        if self.readout_name_ == "frozen_mlp":
            assert isinstance(self.readout_model_, TabularMLP)
            emb = self._embed_for_inference(X_jepa, miss_mask, self.target_encoder_)
            self.readout_model_.eval().to(self.device_)
            outs = []
            for st in range(0, len(emb), 2048):
                xb = torch.from_numpy(emb[st : st + 2048]).to(self.device_)
                outs.append(self.readout_model_(xb).float().cpu().numpy())
            return np.concatenate(outs, axis=0)

        # LP-FT or LP-FT+RawSkip (FineTuneTabJEPA)
        assert isinstance(self.readout_model_, FineTuneTabJEPA)
        self.readout_model_.eval().to(self.device_)
        use_latent_imp = self.config_.missing_strategy == "latent" and bool(miss_mask.any())
        if use_latent_imp:
            # Impute missing slots using the fine-tuned encoder + JEPA predictor!
            emb = self._embed_for_inference(X_jepa, miss_mask, self.readout_model_.encoder)
            outs = []
            for st in range(0, len(emb), 2048):
                zb = torch.from_numpy(emb[st : st + 2048]).to(self.device_)
                xb_r = (
                    torch.from_numpy(X_raw[st : st + 2048]).to(self.device_)
                    if self.readout_model_.raw_dim > 0
                    else None
                )
                outs.append(self.readout_model_.forward_from_embeddings(zb, xb_r).float().cpu().numpy())
            return np.concatenate(outs, axis=0)

        outs = []
        for st in range(0, len(X_jepa), 1024):
            xb_j = torch.from_numpy(X_jepa[st : st + 1024]).to(self.device_)
            xb_r = (
                torch.from_numpy(X_raw[st : st + 1024]).to(self.device_)
                if self.readout_model_.raw_dim > 0
                else None
            )
            outs.append(self.readout_model_(xb_j, xb_r).float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    # ---------------- Superpower Public API ----------------

    def ood_score(self, X: Any, two_sided: bool = False) -> np.ndarray:
        """Zero-label OOD / corruption anomaly score (JEPA-Loc, higher = more anomalous)."""
        self._check_fitted()
        X_jepa, _, _ = self.preprocessor_.transform(X)
        return self.ood_detector_.score(
            self.context_encoder_,
            self.target_encoder_,
            self.predictor_,
            X_jepa,
            device=self.device_,
            two_sided=two_sided,
        )

    def fit_sparse_index(
        self,
        X: Any | None = None,
        *,
        code_dim: int | None = None,
        target_sparsity: float | None = None,
        epochs: int | None = None,
    ) -> "BaseTabJEPA":
        """Train an unsupervised S²-JEPA self-sparsifying code projector & CSR search gallery."""
        self._check_fitted()
        if X is not None:
            X_jepa, _, miss = self.preprocessor_.transform(X)
            emb = self._embed_for_inference(X_jepa, miss, self.target_encoder_)
        else:
            if not hasattr(self, "_train_emb_cache_") or self._train_emb_cache_ is None:
                raise ValueError("Pass gallery data X to fit_sparse_index(X) after load_model().")
            emb = self._train_emb_cache_

        idx = S2SparseIndex(
            code_dim=code_dim or self.config_.sparse_code_dim,
            target_sparsity=target_sparsity or self.config_.sparse_target_sparsity,
            epochs=epochs or self.config_.sparse_epochs,
            seed=self.random_state,
        ).fit(emb, device=self.device_)
        self.sparse_index_ = idx
        return self

    def encode(
        self,
        X: Any,
        *,
        pooling: str = "mean_std",
        sparse: bool = False,
        as_csr: bool = False,
    ) -> np.ndarray | sp.csr_matrix:
        """Return dense (`mean_std`, `tokens`, `flat`) or S²-JEPA sparse embeddings."""
        self._check_fitted()
        X_jepa, _, miss = self.preprocessor_.transform(X)
        emb = self._embed_for_inference(X_jepa, miss, self.target_encoder_)
        if sparse:
            if self.sparse_index_ is None:
                self.fit_sparse_index()
            assert self.sparse_index_ is not None
            return self.sparse_index_.encode(emb, device=self.device_, as_csr=as_csr)
        if pooling == "tokens":
            return emb
        if pooling == "flat":
            return emb.reshape(len(emb), -1)
        if pooling == "mean_std":
            return np.concatenate([emb.mean(axis=1), emb.std(axis=1)], axis=1).astype(np.float32)
        if pooling == "mean":
            return emb.mean(axis=1).astype(np.float32)
        raise ValueError(f"Unknown pooling {pooling!r}. Choose 'mean_std', 'mean', 'tokens', or 'flat'.")

    def search(self, X_query: Any, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Exact cosine similarity search against the S²-JEPA sparse gallery."""
        self._check_fitted()
        if self.sparse_index_ is None:
            self.fit_sparse_index()
        assert self.sparse_index_ is not None
        X_jepa, _, miss = self.preprocessor_.transform(X_query)
        emb_q = self._embed_for_inference(X_jepa, miss, self.target_encoder_)
        return self.sparse_index_.search(emb_q, device=self.device_, k=k)

    def explain_config(self, fitted_only: bool = True) -> str:
        """Return a human-readable summary of dataset profile, auto rules, and readout scores."""
        if fitted_only:
            self._check_fitted()
        p = self.profile_
        c = self.config_
        lines = [
            f"TabJEPA Configuration ({self.__class__.__name__})",
            f"  Dataset   : N={p.n_samples}, D={p.n_features} ({p.n_num} num, {p.n_cat} cat), "
            f"task={p.task_type} (K={p.n_classes}), zero_frac={p.zero_fraction:.2f}",
            f"  Encoder   : d={c.d_model}, L={c.n_layers}, H={c.n_heads} | T/d={p.td_ratio(c.d_model, c.n_reg_tokens):.2f}",
            f"  Objective : {c.target_loss} | visible_weight={c.visible_weight} | "
            f"anti_collapse={c.anti_collapse} | feature_suppression={c.feature_suppression}",
            f"  Missing   : strategy={c.missing_strategy} | TF32={c.tf32_matmul_precision}",
        ]
        if hasattr(self, "readout_name_"):
            lb = ", ".join(f"{k}={v:.4f}" for k, v in self.readout_leaderboard_.items())
            lines.append(f"  Readout   : selected='{self.readout_name_}' (val_loss={self.readout_val_loss_:.4f}) [{lb}]")
        if c.rationale:
            lines.append("  Auto rationale:")
            for note in c.rationale:
                lines.append(f"    - {note}")
        return "\n".join(lines)

    # ---------------- Serialization ----------------

    def save_model(self, path: str | Path) -> Path:
        """Save full TabJEPA model (weights, preprocessor, OOD calibrator, sparse index) to disk."""
        self._check_fitted()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if self.readout_name_ == "hybrid_xgb":
            readout_payload: Any = self.readout_model_
        else:
            readout_payload = {
                k: v.cpu() for k, v in self.readout_model_.state_dict().items()
            }

        blob = {
            "format_version": 1,
            "estimator_class": self.__class__.__name__,
            "init_params": self.get_params(),
            "preprocessor": self.preprocessor_.state_dict(),
            "profile": self.profile_.__dict__,
            "config": self.config_.to_dict(),
            "context_encoder": {k: v.cpu() for k, v in self.context_encoder_.state_dict().items()},
            "target_encoder": {k: v.cpu() for k, v in self.target_encoder_.state_dict().items()},
            "predictor": {k: v.cpu() for k, v in self.predictor_.state_dict().items()},
            "tok_mu": self.tok_mu_,
            "tok_std": self.tok_std_,
            "readout_name": self.readout_name_,
            "readout_val_loss": self.readout_val_loss_,
            "readout_leaderboard": self.readout_leaderboard_,
            "readout_payload": readout_payload,
            "ood_detector": self.ood_detector_.state_dict(),
            "sparse_index": self.sparse_index_.state_dict() if self.sparse_index_ is not None else None,
            "pretrain_time_sec": self.pretrain_time_sec_,
        }
        torch.save(blob, out_path)
        return out_path

    @classmethod
    def load_model(cls, path: str | Path, device: str = "auto") -> "BaseTabJEPA":
        """Load a saved `.tjepa` model file, restoring exact TF32 precision parity."""
        dev = _resolve_device(device)
        blob = torch.load(path, map_location=dev, weights_only=False)
        params = dict(blob["init_params"])
        params["device"] = str(dev)
        est = cls(**params)
        est.device_ = dev
        est.preprocessor_ = TabularPreprocessor.from_state_dict(blob["preprocessor"])
        est.n_features_in_ = est.preprocessor_.n_features_in_
        if est.preprocessor_.classes_ is not None:
            est.classes_ = est.preprocessor_.classes_
        est.profile_ = DatasetProfile(**blob["profile"])
        est.config_ = ResolvedConfig(**blob["config"])

        if dev.type == "cuda":
            torch.set_float32_matmul_precision(est.config_.tf32_matmul_precision)

        c = est.config_
        pre = est.preprocessor_
        ctx_enc = TabularJEPAEncoder(
            num_indices=pre.num_indices_,
            cardinalities=pre.cardinalities_,
            d_model=c.d_model,
            n_layers=c.n_layers,
            n_heads=c.n_heads,
            dim_feedforward=c.dim_feedforward,
            dropout=c.dropout,
            n_reg_tokens=c.n_reg_tokens,
        ).to(dev)
        ctx_enc.load_state_dict(blob["context_encoder"])
        ctx_enc.eval()

        tgt_enc = TabularJEPAEncoder(
            num_indices=pre.num_indices_,
            cardinalities=pre.cardinalities_,
            d_model=c.d_model,
            n_layers=c.n_layers,
            n_heads=c.n_heads,
            dim_feedforward=c.dim_feedforward,
            dropout=c.dropout,
            n_reg_tokens=c.n_reg_tokens,
        ).to(dev)
        tgt_enc.load_state_dict(blob["target_encoder"])
        tgt_enc.eval()

        pred = TabularJEPAPredictor(
            n_tokens=ctx_enc.n_tokens,
            d_model=c.d_model,
            pred_dim=c.pred_dim,
            n_layers=c.pred_layers,
            n_heads=c.pred_heads,
            dim_feedforward=c.pred_ff_dim,
            dropout=c.pred_dropout,
        ).to(dev)
        pred.load_state_dict(blob["predictor"])
        pred.eval()

        est.context_encoder_ = ctx_enc
        est.target_encoder_ = tgt_enc
        est.predictor_ = pred
        est.tok_mu_ = blob["tok_mu"]
        est.tok_std_ = blob["tok_std"]
        est.readout_name_ = blob["readout_name"]
        est.readout_val_loss_ = float(blob["readout_val_loss"])
        est.readout_leaderboard_ = dict(blob["readout_leaderboard"])
        est.pretrain_time_sec_ = float(blob.get("pretrain_time_sec", 0.0))

        n_classes = len(pre.classes_) if pre.classes_ is not None else 1
        out_dim = n_classes if pre.task_type_ == "multiclass" else 1

        if est.readout_name_ == "hybrid_xgb":
            est.readout_model_ = blob["readout_payload"]
        elif est.readout_name_ == "frozen_mlp":
            mlp = TabularMLP(
                input_shape=(tgt_enc.n_tokens, tgt_enc.d_model),
                out_dim=out_dim,
                hidden_dim=c.mlp_hidden,
                n_hidden=c.mlp_layers,
                dropout=c.mlp_dropout,
            ).to(dev)
            mlp.load_state_dict(blob["readout_payload"])
            mlp.eval()
            est.readout_model_ = mlp
        else:
            raw_dim = pre.raw_dim_ if est.readout_name_ == "lp_ft_skip" else 0
            ft_enc = TabularJEPAEncoder(
                num_indices=pre.num_indices_,
                cardinalities=pre.cardinalities_,
                d_model=c.d_model,
                n_layers=c.n_layers,
                n_heads=c.n_heads,
                dim_feedforward=c.dim_feedforward,
                dropout=c.dropout,
                n_reg_tokens=c.n_reg_tokens,
            ).to(dev)
            ft = FineTuneTabJEPA(
                encoder=ft_enc,
                out_dim=out_dim,
                hidden_dim=c.mlp_hidden,
                n_hidden=c.mlp_layers,
                dropout=c.mlp_dropout,
                raw_dim=raw_dim,
            ).to(dev)
            ft.load_state_dict(blob["readout_payload"])
            ft.eval()
            est.readout_model_ = ft

        est.ood_detector_ = JEPALocOODDetector.from_state_dict(blob["ood_detector"])
        est.sparse_index_ = (
            S2SparseIndex.from_state_dict(blob["sparse_index"])
            if blob["sparse_index"] is not None
            else None
        )
        est._train_emb_cache_ = None
        return est


class TabJEPAClassifier(ClassifierMixin, BaseTabJEPA):
    """Scikit-learn / XGBoost-style classifier powered by TabJEPA + SADL."""

    _task_hint = "binary"

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        X_unlabeled: Any | None = None,
        eval_set: tuple[Any, Any] | None = None,
    ) -> "TabJEPAClassifier":
        self._fit_core(X, y, X_unlabeled=X_unlabeled, eval_set=eval_set)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        raw = self._predict_raw(X)
        if self.readout_name_ == "hybrid_xgb":
            return raw
        if self.preprocessor_.task_type_ == "binary":
            p1 = 1.0 / (1.0 + np.exp(-np.clip(raw, -40.0, 40.0)))
            return np.stack([1.0 - p1, p1], axis=1).astype(np.float32)
        # Multiclass softmax
        shifted = raw - raw.max(axis=1, keepdims=True)
        exps = np.exp(shifted)
        return (exps / exps.sum(axis=1, keepdims=True)).astype(np.float32)

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.preprocessor_.inverse_transform_target(idx)


class TabJEPARegressor(RegressorMixin, BaseTabJEPA):
    """Scikit-learn / XGBoost-style regressor powered by TabJEPA + SADL."""

    _task_hint = "regression"

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        X_unlabeled: Any | None = None,
        eval_set: tuple[Any, Any] | None = None,
    ) -> "TabJEPARegressor":
        self._fit_core(X, y, X_unlabeled=X_unlabeled, eval_set=eval_set)
        return self

    def predict(self, X: Any) -> np.ndarray:
        raw = self._predict_raw(X)
        return self.preprocessor_.inverse_transform_target(raw)
