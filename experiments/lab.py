"""Missing-aware fine-tuning of a cached TabJEPA backbone, with controls.

Variant syntax: init[+aug][+ema][+noskip][+lr<encoder lr>][+hlr<head lr>][+bs<batch>]
                [+muon<lr multiplier>]   e.g. `jepa+aug+ema`, `scratch+aug`.
  init: `jepa` (v0.2 pretrained encoder), `scratch` (same architecture, random weights) or the
        name of a pretraining variant saved by pretrain_variants.py (e.g. `col-res`).
  aug : hide random feature tokens during supervised training (learned per-column mask token).
  ema : evaluate and keep an exponential moving average of the weights.
  noskip: the head sees encoder tokens and missing flags only, not the raw PLE features.
  muon: hidden 2D weights use Muon (learning rates scaled as in AdamW); everything else keeps AdamW.
Checkpoint selection uses validation data only.
"""

from __future__ import annotations

import copy
import fcntl
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from common import RES, apply_mask, mcar_mask, save, score
from data import load

from tabjepa import TabJEPAClassifier, TabJEPARegressor
from tabjepa.architecture import FineTuneTabM, HLGaussCodec, init_jepa_weights
from tabjepa.pretrain import set_all_seeds
from tabjepa.readout import _tabm_aggregate_outputs, _tabm_eval_sample_loss, _tabm_member_loss

DEV = torch.device("cuda")


class MissingAwareTabM(nn.Module):
    """JEPA encoder + PLE skip + TabM head in which any subset of columns may be hidden."""

    def __init__(self, enc, out_dim: int, cfg, skip_slices, raw_to_tok, use_skip: bool = True) -> None:
        super().__init__()
        D, skip = len(skip_slices), skip_slices[-1][1] if use_skip else 0
        self.use_skip = use_skip
        self.net = FineTuneTabM(enc, out_dim, k=cfg.tabm_k, hidden_dim=cfg.mlp_hidden, n_hidden=cfg.tabm_layers,
                                dropout=cfg.mlp_dropout, skip_dim=skip + D)
        self.mask_tok = nn.Parameter(torch.zeros(enc.n_tokens, enc.d_model))
        nn.init.normal_(self.mask_tok, std=0.02)
        col_of_skip = torch.cat([torch.full((e - s,), c) for c, (s, e) in enumerate(skip_slices)])
        self.register_buffer("col_of_skip", col_of_skip.long())
        self.register_buffer("tok_of_col", torch.tensor([raw_to_tok[c] for c in range(D)]))

    def forward(self, x, xs, miss):
        enc = self.net.encoder
        tok = enc.embed_tokens(x)
        m_tok = torch.zeros(tok.shape[:2], dtype=torch.bool, device=x.device)
        m_tok[:, self.tok_of_col] = miss
        tok = torch.where(m_tok.unsqueeze(-1), self.mask_tok.unsqueeze(0), tok)
        skip = miss.float()
        if self.use_skip:
            skip = torch.cat([xs.masked_fill(miss[:, self.col_of_skip], 0.0), skip], dim=1)
        return self.net.forward_from_embeddings(enc.encode_tokens(tok), skip)


def train(m, views, y, variant: str, seed: int, epochs: int = 40, patience: int = 7, enc_file: Path | None = None):
    parts = variant.split("+")
    cfg, pre, task = m.config_, m.preprocessor_, m.preprocessor_.task_type_
    enc_lr = next((float(p[2:]) for p in parts if p.startswith("lr")), 1e-4 if parts[0] != "scratch" else 4e-4)
    head_lr = next((float(p[3:]) for p in parts if p.startswith("hlr")), 1e-3)
    aug, use_ema = "aug" in parts, "ema" in parts
    set_all_seeds(seed)
    enc = copy.deepcopy(m.target_encoder_).to(DEV)
    if enc_file is not None:
        enc.load_state_dict(torch.load(enc_file, map_location=DEV))
    if parts[0] == "scratch":
        for mod in enc.modules():
            if isinstance(mod, nn.MultiheadAttention):
                mod._reset_parameters()
        enc.apply(init_jepa_weights)
        for n, p in enc.tokenizer.named_parameters():
            nn.init.normal_(p, std=0.1 if "freq" in n else p.detach().std().item() or 0.02)
    hl = HLGaussCodec(float(y[0].min()), float(y[0].max()), cfg.hl_gauss_bins, cfg.hl_gauss_sigma_ratio).to(DEV) \
        if task == "regression" else None
    out = hl.n_bins if hl else (len(pre.classes_) if task == "multiclass" else 1)
    model = MissingAwareTabM(enc, out, cfg, pre.ple_skip_slices_, pre.token_maps(cfg.n_reg_tokens)[1],
                             use_skip="noskip" not in parts).to(DEV)
    for p in model.parameters():
        p.requires_grad_(True)
    ids = {id(p) for p in model.net.encoder.parameters()}
    opt = torch.optim.AdamW([
        {"params": list(model.net.encoder.parameters()), "lr": enc_lr, "weight_decay": 1e-4},
        {"params": [p for p in model.parameters() if id(p) not in ids], "lr": head_lr, "weight_decay": 3e-4}], fused=True)
    opts = [opt]
    mu = next((float(p[4:] or 1) for p in parts if p.startswith("muon")), None)
    if mu is not None:
        hidden = {id(p) for k, p in model.named_parameters() if p.ndim == 2 and k.endswith("weight")
                  and (".transformer." in k or k.endswith("encoder.fc.weight") or "head_tabm.blocks" in k)}
        groups = [[p for p in g["params"] if id(p) in hidden] for g in opt.param_groups]
        for g in opt.param_groups:
            g["params"] = [p for p in g["params"] if id(p) not in hidden]
        opts.append(torch.optim.Muon(
            [{"params": ps, "lr": mu * g["lr"], "weight_decay": g["weight_decay"]}
             for ps, g in zip(groups, opt.param_groups, strict=True)], adjust_lr_fn="match_rms_adamw"))
    n, bs = len(y[0]), 256 if len(y[0]) < 50_000 else 512
    bs = next((int(p[2:]) for p in parts if p.startswith("bs")), bs)
    ipe = n // bs
    total, warm = epochs * ipe, 2 * ipe
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lambda s: (s + 1) / warm if s < warm else
                                                0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
              for o in opts]
    ema = copy.deepcopy(model).eval() if use_ema else None
    g = torch.Generator(device=DEV).manual_seed(seed)
    D = len(pre.ple_skip_slices_)

    @torch.inference_mode()
    def predict(net, v):
        net.eval()
        return torch.cat([_tabm_aggregate_outputs(net(*(t[i:i + 2048] for t in v)), task, hl)[0]
                          for i in range(0, len(v[0]), 2048)])

    def val_loss(net) -> float:
        ls = [_tabm_eval_sample_loss(predict(net, views[k]), y[1], task).mean().item()
              for k in (("va", "va_nan") if aug else ("va",))]
        return sum(ls) / len(ls)

    best, state, bad, step, t0 = float("inf"), None, 0, 0, time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEV, generator=g)
        for b in range(ipe):
            i = perm[b * bs:(b + 1) * bs]
            miss = views["tr"][2][i]
            if aug:  # half of the rows lose a U(0, 0.7) share of their columns
                rate = 0.7 * torch.rand(bs, 1, device=DEV, generator=g)
                hit = torch.rand(bs, 1, device=DEV, generator=g) < 0.5
                miss = miss | (hit & (torch.rand(bs, D, device=DEV, generator=g) < rate))
            loss = _tabm_member_loss(model(views["tr"][0][i], views["tr"][1][i], miss), y[0][i], task, hl).mean()
            model.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in (*opts, *scheds):
                o.step()
            step += 1
            if ema is not None:
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()),
                                         1 - min(0.998, (1 + step) / (10 + step)))
        net = ema if ema is not None else model
        vl = val_loss(net)
        if vl < best - 1e-6:
            best, bad, state = vl, 0, copy.deepcopy(net.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    preds = {k: predict(model, views[k]).float().cpu().numpy() for k in ("va", "va_nan", "te", "nan")}
    return best, preds, ep + 1, time.perf_counter() - t0


def main() -> None:
    ds, seed, cache, variants = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
    torch.set_float32_matmul_precision("high")
    d = load(ds)
    reg = d["task"] == "regression"
    own = cache / f"{ds}_s{seed}.tjepa"
    if not own.exists():  # preprocessing and config do not depend on the seed; pretrained weights do
        assert all(v.startswith("scratch") for v in variants), "this seed has no pretrained backbone"
        own = cache / f"{ds}_s0.tjepa"
    m = (TabJEPARegressor if reg else TabJEPAClassifier).load_model(str(own))
    pre = m.preprocessor_
    y_np = [pre.transform_target(t) for t in d["y"]]
    y = [torch.from_numpy(t).to(DEV) for t in y_np]

    def view(X):
        xm, _, xp, miss = m._prepare_views(X)
        return [torch.from_numpy(np.ascontiguousarray(a)).to(DEV) for a in (xm, xp, miss)]

    nan = lambda X, s: apply_mask(X, mcar_mask(len(X), pre.n_features_in_, s))  # noqa: E731
    views = {"tr": view(d["X"][0]), "va": view(d["X"][1]), "te": view(d["X"][2]),
             "va_nan": view(nan(d["X"][1], 8)), "nan": view(nan(d["X"][2], 100))}
    y_te = y_np[2] if reg else y_np[2].astype(np.int64)
    for v in variants:
        lock = open(cache / f"{ds}_s{seed}_{v}.lock", "w")  # noqa: SIM115  (one run per result)
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (RES / "lab" / f"{ds}_s{seed}_{v}.json").exists():
            continue
        init = v.split("+")[0]
        f = None if init in ("jepa", "scratch") else cache / f"enc_{ds}_{init}_s{seed}.pt"
        vl, P, ep, sec = train(m, views, y, v, seed, enc_file=f)
        res = {"dataset": ds, "seed": seed, "variant": v, "val_loss": vl, "epochs": ep, "fit_sec": sec,
               "clean": score(P["te"], y_te, reg, pre.y_std_), "nan40": score(P["nan"], y_te, reg, pre.y_std_)}
        save("lab", f"{ds}_s{seed}_{v}", res, P)
        print("OK", ds, seed, v, f"val={vl:.5f}", res["clean"], res["nan40"], f"ep={ep} {sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
