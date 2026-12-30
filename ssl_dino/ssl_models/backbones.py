from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Iterable, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


def _ensure_pupil2_on_path() -> None:
    env_root = os.environ.get("PUPIL_ROOT", "") or os.environ.get("PUPIL2_ROOT", "")
    candidates = [
        Path(env_root) if env_root else None,
        Path(__file__).resolve().parents[2] / "classification",
        Path(__file__).resolve().parents[2] / "Pupil-2.0",
    ]
    for cand in candidates:
        if cand is not None and (cand / "models" / "butterflow.py").is_file():
            s = str(cand.resolve())
            if s not in sys.path:
                sys.path.insert(0, s)
            return


class PupilNanoEncoder(nn.Module):


    def __init__(self, drop_path_rate: float = 0.1, ablation: str = "full") -> None:
        super().__init__()
        _ensure_pupil2_on_path()
        try:
            from models.butterflow import build_model
        except ImportError as exc:
            raise ImportError(
                "Could not import Pupil classification/models/butterflow.py. "
                "Keep ssl_dino/ alongside classification/ or set PUPIL_ROOT."
            ) from exc
        model = build_model(
            variant="nano",
            drop_path_rate=drop_path_rate,
            ablation=ablation,
            use_triton=torch.cuda.is_available(),
        )
        for st in model.stages:
            for blk in st.blocks:
                if blk.local is not None:
                    blk.local.allow_window_pad = True
        self.stem = model.stem
        self.downsamples = model.downsamples
        self.stages = model.stages
        self.norm = model.norm
        self.embed_dim = int(model.feature_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for down, stage in zip(self.downsamples, self.stages):
            x = stage(down(x))
        return self.norm(x.mean(dim=(-2, -1)))


class GFNetHTiEncoder(nn.Module):


    def __init__(self, drop_path_rate: float = 0.1) -> None:
        super().__init__()
        from .third_party import gfnet
        self.net = gfnet.GFNetPyramid(
            img_size=224,
            patch_size=4,
            num_classes=0,
            embed_dim=[64, 128, 256, 512],
            depth=[3, 3, 10, 3],
            mlp_ratio=[4, 4, 4, 4],
            drop_path_rate=drop_path_rate,
            no_layerscale=False,
        )
        self.embed_dim = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net.forward_features(x)


class DFFormerNanoEncoder(nn.Module):


    def __init__(self, drop_path_rate: float = 0.1) -> None:
        super().__init__()
        from .third_party import dfformer
        self.net = dfformer.MetaFormer(
            depths=[3, 3, 12, 3],
            dims=[48, 96, 192, 384],
            token_mixers=dfformer.DynamicFilter,
            head_fn=nn.Identity,
            num_classes=0,
            drop_path_rate=drop_path_rate,
            input_size=(3, 224, 224),
        )
        self.embed_dim = 384

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SwinNanoEncoder(nn.Module):


    def __init__(self, drop_path_rate: float = 0.1) -> None:
        super().__init__()
        from timm.models.swin_transformer import SwinTransformer
        self.net = SwinTransformer(
            img_size=224,
            patch_size=4,
            embed_dim=64,
            depths=(2, 2, 6, 2),
            num_heads=(2, 4, 8, 16),
            window_size=7,
            num_classes=0,
            drop_path_rate=drop_path_rate,
            strict_img_size=False,
            dynamic_img_pad=True,
        )
        self.embed_dim = int(self.net.num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TorchvisionResNetEncoder(nn.Module):
    def __init__(self, arch: str) -> None:
        super().__init__()
        fn = getattr(tv_models, arch)
        net = fn(weights=None)
        self.embed_dim = int(net.fc.in_features)
        net.fc = nn.Identity()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TimmEncoder(nn.Module):
    def __init__(self, model_name: str, drop_path_rate: float = 0.1, dynamic_img_size: bool = False) -> None:
        super().__init__()
        kwargs = dict(pretrained=False, num_classes=0, drop_path_rate=drop_path_rate)
        if dynamic_img_size:
            kwargs["dynamic_img_size"] = True
        self.net = timm.create_model(model_name, **kwargs)
        self.embed_dim = int(self.net.num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


SUPPORTED_BACKBONES = (
    "pupil_n",
    "pupil_n_fixed",
    "resnet18",
    "resnet50",
    "vit_tiny",
    "vit_small",
    "convnext_pico",
    "convnext_nano",
    "swin_n",
    "gfnet_h_ti",
    "dfformer_n",
)


def list_backbones() -> Tuple[str, ...]:
    return SUPPORTED_BACKBONES


def build_backbone(name: str, drop_path_rate: float = 0.1) -> Tuple[nn.Module, int]:
    key = name.lower()
    if key == "pupil_n":
        enc = PupilNanoEncoder(drop_path_rate=drop_path_rate, ablation="full")
        return enc, enc.embed_dim
    if key == "pupil_n_fixed":
        enc = PupilNanoEncoder(drop_path_rate=drop_path_rate, ablation="fixed")
        return enc, enc.embed_dim
    if key == "swin_n":
        enc = SwinNanoEncoder(drop_path_rate=drop_path_rate)
        return enc, enc.embed_dim
    if key == "gfnet_h_ti":
        enc = GFNetHTiEncoder(drop_path_rate=drop_path_rate)
        return enc, enc.embed_dim
    if key == "dfformer_n":
        enc = DFFormerNanoEncoder(drop_path_rate=drop_path_rate)
        return enc, enc.embed_dim
    if key in ("resnet18", "resnet50"):
        enc = TorchvisionResNetEncoder(key)
        return enc, enc.embed_dim
    if key == "vit_tiny":
        enc = TimmEncoder("vit_tiny_patch16_224", drop_path_rate=drop_path_rate, dynamic_img_size=True)
        return enc, enc.embed_dim
    if key == "vit_small":
        enc = TimmEncoder("vit_small_patch16_224", drop_path_rate=drop_path_rate, dynamic_img_size=True)
        return enc, enc.embed_dim
    if key == "convnext_pico":
        enc = TimmEncoder("convnext_pico", drop_path_rate=drop_path_rate)
        return enc, enc.embed_dim
    if key == "convnext_nano":
        enc = TimmEncoder("convnext_nano", drop_path_rate=drop_path_rate)
        return enc, enc.embed_dim
    raise ValueError(f"Unsupported backbone {name!r}; choose from {SUPPORTED_BACKBONES}")


class DINOHead(nn.Module):


    def __init__(
        self,
        in_dim: int,
        out_dim: int = 65536,
        use_bn: bool = False,
        norm_last_layer: bool = True,
        nlayers: int = 3,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
    ) -> None:
        super().__init__()
        nlayers = max(nlayers, 1)
        if nlayers == 1:
            self.mlp = nn.Linear(in_dim, bottleneck_dim)
        else:
            layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim)]
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.GELU())
            for _ in range(nlayers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                if use_bn:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.GELU())
            layers.append(nn.Linear(hidden_dim, bottleneck_dim))
            self.mlp = nn.Sequential(*layers)

        self.apply(self._init_weights)
        self.last_layer = nn.utils.parametrizations.weight_norm(
            nn.Linear(bottleneck_dim, out_dim, bias=False)
        )
        with torch.no_grad():
            self.last_layer.parametrizations.weight.original0.fill_(1.0)
        if norm_last_layer:
            self.last_layer.parametrizations.weight.original0.requires_grad = False

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        x = F.normalize(x, dim=-1, p=2)
        return self.last_layer(x)


class MultiCropWrapper(nn.Module):


    def __init__(self, backbone: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, views: list[torch.Tensor] | torch.Tensor, return_feats: bool = False):
        if isinstance(views, torch.Tensor):
            feats = self.backbone(views)
            logits = self.head(feats)
            if return_feats:
                return logits, feats
            return logits
        resolutions = [tuple(v.shape[-2:]) for v in views]

        idx_groups: list[list[int]] = []
        for idx, res in enumerate(resolutions):
            if idx_groups and resolutions[idx_groups[-1][0]] == res:
                idx_groups[-1].append(idx)
            else:
                idx_groups.append([idx])

        feat_chunks: list[torch.Tensor] = []
        for grp in idx_groups:
            cat_in = torch.cat([views[i] for i in grp], dim=0)
            feat_chunks.append(self.backbone(cat_in))

        feats = torch.cat(feat_chunks, dim=0)
        logits = self.head(feats)
        if return_feats:
            return logits, feats
        return logits
