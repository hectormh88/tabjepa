"""Optional frozen multi-layer vision feature extractor for TabJEPA Multimodal (`tabjepa[vision]`).

Supports:
  - Precomputed NumPy visual token arrays `(N, 65, D)`, `(N, 17, D)`, or `(N, D)` with ZERO
    vision dependencies required (pure NumPy / PyTorch).
  - Raw image paths, `pathlib.Path`, `PIL.Image.Image`, or `None`/`NaN` (missing images) via
    lazy optional imports (`pillow`, `torchvision`, `transformers`, `timm`).

Built-in multi-layer `8x8` (`65`-token) vision backbone registry:
  - `"dinov2"`   : `facebook/dinov2-base` (224x224, layers [8, 10, 12], general SSL default)
  - `"dinov3"`   : `timm/vit_base_patch16_dinov3.lvd1689m` (256x256, layers [7, 9, 11], MulTaBench SSL)
  - `"rad-dino"` : `microsoft/rad-dino` (518x518 native, layers [8, 10, 12], medical chest X-rays)
  - `"siglip2"`  : `google/siglip2-base-patch16-224` (224x224, layers [8, 10, 12], vision-language)
  - Custom IDs   : Any Hugging Face ViT model ID or `"timm:<model_name>"`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class VisionBackboneSpec:
    """Metadata describing a built-in frozen vision backbone."""

    name: str
    backend: str  # "hf_dinov2" | "timm_dinov3" | "hf_siglip" | "hf_auto" | "timm_auto"
    model_id: str
    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    layers: tuple[int, ...]
    embed_dim: int
    tta_recommended: bool = True
    notes: str = ""


VISION_BACKBONES: dict[str, VisionBackboneSpec] = {
    "dinov2": VisionBackboneSpec(
        name="dinov2",
        backend="hf_dinov2",
        model_id="facebook/dinov2-base",
        image_size=224,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        layers=(8, 10, 12),
        embed_dim=768,
        tta_recommended=True,
        notes="General-purpose self-supervised ViT-B/14 (Apache-2.0); strong on natural/organic imagery.",
    ),
    "dinov3": VisionBackboneSpec(
        name="dinov3",
        backend="timm_dinov3",
        model_id="hf-hub:timm/vit_base_patch16_dinov3.lvd1689m",
        image_size=256,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        layers=(7, 9, 11),
        embed_dim=768,
        tta_recommended=True,
        notes="MulTaBench standard self-supervised ViT-B/16; strong on objects, products, and vehicles.",
    ),
    "rad-dino": VisionBackboneSpec(
        name="rad-dino",
        backend="hf_dinov2",
        model_id="microsoft/rad-dino",
        image_size=518,
        mean=(0.5307, 0.5307, 0.5307),
        std=(0.2583, 0.2583, 0.2583),
        layers=(8, 10, 12),
        embed_dim=768,
        tta_recommended=True,
        notes="Microsoft Research radiology ViT-B/14 pretrained on ~800k chest X-rays at 518x518.",
    ),
    "siglip2": VisionBackboneSpec(
        name="siglip2",
        backend="hf_siglip",
        model_id="google/siglip2-base-patch16-224",
        image_size=224,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        layers=(8, 10, 12),
        embed_dim=768,
        tta_recommended=False,
        notes="Google vision-language ViT-B/16 (Apache-2.0); note: visual TTA is not recommended under blur.",
    ),
}


def resolve_backbone_spec(backbone: str) -> VisionBackboneSpec:
    """Resolve a short alias (`'dinov2'`, `'dinov3'`, `'rad-dino'`, `'siglip2'`) or custom model ID."""
    key = backbone.strip().lower()
    if key in VISION_BACKBONES:
        return VISION_BACKBONES[key]
    if backbone.startswith("timm:"):
        model_id = backbone[len("timm:") :]
        return VisionBackboneSpec(
            name=backbone,
            backend="timm_auto",
            model_id=model_id,
            image_size=224,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            layers=(),
            embed_dim=768,
            tta_recommended=True,
            notes="Custom timm vision backbone.",
        )
    return VisionBackboneSpec(
        name=backbone,
        backend="hf_auto",
        model_id=backbone,
        image_size=224,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        layers=(),
        embed_dim=768,
        tta_recommended=True,
        notes="Custom Hugging Face vision backbone.",
    )


def _require_vision_deps(need_timm: bool = False) -> tuple[Any, Any, Any, Any]:
    """Lazily import optional `tabjepa[vision]` packages with an actionable install message."""
    missing: list[str] = []
    try:
        from PIL import Image as PILImage
    except ImportError:
        PILImage = None
        missing.append("pillow")
    try:
        from torchvision import transforms as tv_transforms
    except ImportError:
        tv_transforms = None
        missing.append("torchvision")
    try:
        import transformers
    except ImportError:
        transformers = None
        missing.append("transformers")

    timm_mod = None
    if need_timm:
        try:
            import timm as timm_mod
        except ImportError:
            missing.append("timm")

    if missing:
        raise ImportError(
            f"Missing optional vision dependencies ({', '.join(missing)}). "
            'Install them with: pip install "tabjepa[vision]"'
        )
    return PILImage, tv_transforms, transformers, timm_mod


def _is_missing_image_entry(item: Any) -> bool:
    if item is None:
        return True
    if isinstance(item, (float, np.floating)) and not np.isfinite(float(item)):
        return True
    if isinstance(item, str) and item.strip() == "":
        return True
    return False


def is_precomputed_visual_array(images: Any) -> bool:
    """Return True if `images` is already a numeric NumPy array or PyTorch tensor of visual embeddings."""
    if isinstance(images, torch.Tensor):
        return images.ndim in (2, 3) and images.is_floating_point()
    if isinstance(images, np.ndarray):
        return images.ndim in (2, 3) and np.issubdtype(images.dtype, np.number)
    return False


def normalize_precomputed_tokens(
    images: np.ndarray | torch.Tensor,
    img_valid: np.ndarray | None = None,
    grid_size: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize precomputed visual arrays to `(N, L, D)` float32 + boolean `img_valid [N]`.

    Supported input shapes:
      - `(N, D)`       : Single global image vector -> expanded to `(N, 17, D)` cleanly (`CLS + 4x4` broadcast)
      - `(N, 17, D)`   : Coarse `[CLS, 4x4]` spatial tokens -> preserved directly
      - `(N, 65, D)`   : Fine `[CLS, 8x8]` spatial tokens -> preserved directly
      - `(N, 1+G*G, D)`: Arbitrary square patch grid -> adaptive pooled to `grid_size x grid_size` if `G > grid_size`
    Rows with any non-finite value or exact all-zero norm are automatically flagged `img_valid=False`.
    """
    arr = images.detach().cpu().numpy() if isinstance(images, torch.Tensor) else np.asarray(images)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        # Single vector per image (e.g. external CLIP/ResNet vector) -> repeat to 17-token format
        arr = np.repeat(arr[:, None, :], 17, axis=1)
    elif arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D precomputed visual array, got shape {arr.shape}")

    N, L, D = arr.shape
    if L == 1:
        arr = np.repeat(arr, 17, axis=1)
        L = 17
    elif L not in (17, 65):
        g = int(round(math.sqrt(max(1, L - 1))))
        if g * g != L - 1:
            raise ValueError(
                f"Expected visual token length 1, 17 (CLS+4x4), 65 (CLS+8x8), or 1+G*G; got {L}."
            )
        if g != grid_size:
            t = torch.from_numpy(arr)
            cls_t = t[:, :1, :]
            sp = t[:, 1:, :].transpose(1, 2).reshape(N, D, g, g)
            sp = F.adaptive_avg_pool2d(sp, (grid_size, grid_size)).flatten(2).transpose(1, 2)
            arr = torch.cat([cls_t, sp], dim=1).numpy()

    finite_row = np.isfinite(arr).all(axis=(1, 2))
    arr_clean = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32, copy=False)
    nonzero_row = np.abs(arr_clean).sum(axis=(1, 2)) > 1e-8
    auto_valid = finite_row & nonzero_row

    if img_valid is not None:
        valid = np.asarray(img_valid, dtype=bool).reshape(-1)
        if len(valid) != N:
            raise ValueError(f"img_valid length {len(valid)} does not match images length {N}.")
        valid = valid & finite_row
    else:
        valid = auto_valid

    arr_clean = arr_clean.copy()
    arr_clean[~valid] = 0.0
    return arr_clean, valid


class VisionFeatureExtractor:
    """Lazy, GPU-accelerated frozen multi-layer vision feature extractor (`1 CLS + 8x8` fine tokens).

    Uses multi-layer intermediate fusion (`Perception Encoder` / `RAD-DINO` multi-layer insight)
    and adaptive `8x8` spatial pooling so downstream `TabJEPAMultimodal*` estimators can attend
    selectively over fine spatial patches conditioned on tabular context.
    """

    def __init__(
        self,
        backbone: str = "dinov2",
        *,
        grid_size: int = 8,
        batch_size: int = 64,
        device: str = "auto",
        use_amp_bf16: bool = True,
        image_root: str | Path | None = None,
    ) -> None:
        self.backbone = str(backbone)
        self.spec = resolve_backbone_spec(self.backbone)
        self.grid_size = int(grid_size)
        self.batch_size = int(batch_size)
        self.device_arg = str(device)
        self.use_amp_bf16 = bool(use_amp_bf16)
        self.image_root = Path(image_root) if image_root is not None else None
        self._model: Any = None
        self._transform: Any = None
        self._embed_dim: int | None = None

    def _resolve_device(self) -> torch.device:
        if self.device_arg == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device_arg)

    def _load(self) -> None:
        if self._model is not None:
            return
        need_timm = self.spec.backend in ("timm_dinov3", "timm_auto")
        _, tv_transforms, transformers, timm_mod = _require_vision_deps(need_timm=need_timm)
        dev = self._resolve_device()

        img_size = self.spec.image_size
        mean = list(self.spec.mean)
        std = list(self.spec.std)

        if self.spec.backend == "timm_dinov3":
            model = timm_mod.create_model(self.spec.model_id, pretrained=True).to(dev).eval()
            cfg = timm_mod.data.resolve_model_data_config(model)
            img_size = int(cfg["input_size"][-1])
            mean = list(cfg["mean"])
            std = list(cfg["std"])
            self._embed_dim = int(getattr(model, "embed_dim", self.spec.embed_dim))
        elif self.spec.backend == "timm_auto":
            model = timm_mod.create_model(self.spec.model_id, pretrained=True).to(dev).eval()
            cfg = timm_mod.data.resolve_model_data_config(model)
            img_size = int(cfg["input_size"][-1])
            mean = list(cfg["mean"])
            std = list(cfg["std"])
            self._embed_dim = int(getattr(model, "num_features", self.spec.embed_dim))
        elif self.spec.backend == "hf_siglip":
            full = transformers.AutoModel.from_pretrained(self.spec.model_id)
            model = getattr(full, "vision_model", full).to(dev).eval()
            self._embed_dim = int(getattr(model.config, "hidden_size", self.spec.embed_dim))
        else:  # hf_dinov2 / hf_auto
            try:
                proc = transformers.AutoImageProcessor.from_pretrained(self.spec.model_id)
                if hasattr(proc, "image_mean") and proc.image_mean is not None:
                    mean = list(proc.image_mean)
                if hasattr(proc, "image_std") and proc.image_std is not None:
                    std = list(proc.image_std)
                if hasattr(proc, "crop_size") and isinstance(proc.crop_size, dict) and "height" in proc.crop_size:
                    img_size = int(proc.crop_size["height"])
                elif hasattr(proc, "size") and isinstance(proc.size, dict) and "height" in proc.size:
                    img_size = int(proc.size["height"])
            except Exception:
                pass
            model = transformers.AutoModel.from_pretrained(self.spec.model_id).to(dev).eval()
            self._embed_dim = int(getattr(model.config, "hidden_size", self.spec.embed_dim))

        for p in model.parameters():
            p.requires_grad_(False)

        resize_to = img_size if img_size >= 500 else int(round(img_size * 256 / 224))
        self._transform = tv_transforms.Compose(
            [
                tv_transforms.Resize(resize_to, interpolation=tv_transforms.InterpolationMode.BICUBIC),
                tv_transforms.CenterCrop(img_size),
                tv_transforms.ToTensor(),
                tv_transforms.Normalize(mean=mean, std=std),
            ]
        )
        self._model = model

    def _open_pil(self, item: Any, pil_mod: Any) -> Any:
        if isinstance(item, pil_mod.Image):
            return item.convert("RGB")
        p = Path(str(item))
        if not p.is_absolute() and self.image_root is not None:
            p = self.image_root / p
        with pil_mod.open(p) as img:
            return img.convert("RGB")

    @torch.inference_mode()
    def _forward_batch(self, px: torch.Tensor) -> torch.Tensor:
        """Return `(B, 1 + grid_size^2, D)` float32 multi-layer visual tokens."""
        g = self.grid_size
        dev_type = px.device.type
        use_amp = self.use_amp_bf16 and dev_type == "cuda"
        with torch.amp.autocast(dev_type, dtype=torch.bfloat16, enabled=use_amp):
            if self.spec.backend == "timm_dinov3":
                idxs = list(self.spec.layers)
                _, inters = self._model.forward_intermediates(
                    px, indices=idxs, return_prefix_tokens=True, norm=True
                )
                d = int(inters[0][0].shape[1])
                cls_avg = sum(F.layer_norm(p[:, :1, :].float(), (d,)) for _, p in inters) / len(inters)
                sp_avg = (
                    sum(
                        F.layer_norm(s.float().permute(0, 2, 3, 1), (d,)).permute(0, 3, 1, 2)
                        for s, _ in inters
                    )
                    / len(inters)
                )
                spatial = F.adaptive_avg_pool2d(sp_avg, (g, g)).flatten(2).transpose(1, 2)
                return torch.cat([cls_avg, spatial], dim=1)

            if self.spec.backend == "hf_siglip":
                res = self._model(pixel_values=px, output_hidden_states=True)
                d = int(res.last_hidden_state.shape[-1])
                hs_all = res.hidden_states
                idxs = [i for i in self.spec.layers if i < len(hs_all)] or [len(hs_all) - 1]
                sp_seq = sum(F.layer_norm(hs_all[i].float(), (d,)) for i in idxs) / len(idxs)
                B, npatch, _ = sp_seq.shape
                gs = int(round(math.sqrt(npatch)))
                grid = sp_seq.transpose(1, 2).reshape(B, d, gs, gs)
                spatial = F.adaptive_avg_pool2d(grid, (g, g)).flatten(2).transpose(1, 2)
                g_tok = F.layer_norm(res.pooler_output.float(), (d,)).unsqueeze(1)
                return torch.cat([g_tok, spatial], dim=1)

            if self.spec.backend == "timm_auto":
                feats = self._model.forward_features(px)
                if feats.ndim == 4:
                    B, C, _, _ = feats.shape
                    g_tok = feats.float().mean(dim=(2, 3), keepdim=False).unsqueeze(1)
                    sp = F.adaptive_avg_pool2d(feats.float(), (g, g)).flatten(2).transpose(1, 2)
                    return torch.cat([g_tok, sp], dim=1)
                d = int(feats.shape[-1])
                n_pref = int(getattr(self._model, "num_prefix_tokens", 1))
                g_tok = feats[:, :1, :].float()
                patches = feats[:, n_pref:, :].float()
                gs = int(round(math.sqrt(patches.shape[1])))
                grid = patches.transpose(1, 2).reshape(px.size(0), d, gs, gs)
                sp = F.adaptive_avg_pool2d(grid, (g, g)).flatten(2).transpose(1, 2)
                return torch.cat([g_tok, sp], dim=1)

            # hf_dinov2 / hf_auto
            res = self._model(pixel_values=px, output_hidden_states=True)
            hs_all = res.hidden_states
            d = int(res.last_hidden_state.shape[-1])
            idxs = [i for i in self.spec.layers if i < len(hs_all)] or [len(hs_all) - 1]
            fused = sum(F.layer_norm(hs_all[i].float(), (d,)) for i in idxs) / len(idxs)
            cls_tok = fused[:, :1, :]
            patches = fused[:, 1:, :]
            gs = int(round(math.sqrt(patches.shape[1])))
            if gs * gs == patches.shape[1]:
                grid = patches.transpose(1, 2).reshape(px.size(0), d, gs, gs)
                sp = F.adaptive_avg_pool2d(grid, (g, g)).flatten(2).transpose(1, 2)
                return torch.cat([cls_tok, sp], dim=1)
            # Non-patch HF model fallback
            mean_p = patches.mean(dim=1, keepdim=True).expand(-1, g * g, -1)
            return torch.cat([cls_tok, mean_p], dim=1)

    def extract(
        self,
        images: Any,
        *,
        img_valid: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract `(vis_tokens [N, 1+G*G, D] float32, img_valid [N] bool)` from arrays or raw images."""
        if is_precomputed_visual_array(images):
            return normalize_precomputed_tokens(images, img_valid=img_valid, grid_size=self.grid_size)

        items = list(images)
        N = len(items)
        if N == 0:
            raise ValueError("Cannot extract visual features from an empty image sequence.")

        self._load()
        PILImage, _, _, _ = _require_vision_deps(need_timm=False)
        dev = self._resolve_device()
        n_tok = 1 + self.grid_size * self.grid_size

        valid_indices: list[int] = []
        valid_mask = np.zeros(N, dtype=bool)
        for i, item in enumerate(items):
            if not _is_missing_image_entry(item):
                valid_indices.append(i)
                valid_mask[i] = True
        if img_valid is not None:
            user_v = np.asarray(img_valid, dtype=bool).reshape(-1)
            if len(user_v) != N:
                raise ValueError(f"img_valid length {len(user_v)} does not match images length {N}.")
            valid_mask &= user_v
            valid_indices = [i for i in valid_indices if valid_mask[i]]

        embed_dim = int(self._embed_dim or self.spec.embed_dim)
        out = np.zeros((N, n_tok, embed_dim), dtype=np.float32)

        bs = max(1, self.batch_size)
        for start in range(0, len(valid_indices), bs):
            batch_idx = valid_indices[start : start + bs]
            tensors = [self._transform(self._open_pil(items[i], PILImage)) for i in batch_idx]
            px = torch.stack(tensors, dim=0).to(dev, non_blocking=True)
            toks = self._forward_batch(px).cpu().numpy().astype(np.float32)
            if toks.shape[-1] != out.shape[-1]:
                out = np.zeros((N, n_tok, toks.shape[-1]), dtype=np.float32)
            out[batch_idx] = toks

        return out, valid_mask
