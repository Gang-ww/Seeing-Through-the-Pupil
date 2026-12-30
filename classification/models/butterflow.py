from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .spectral import GroupedLinear, SpatialParameterPredictor, SpectralExpertFilter

SWIGLU_DEFAULT_EXPANSION = 8.0 / 3.0
DEFAULT_DROP_PATH = 0.1


def drop_path_mask(x: torch.Tensor, probability: float, training: bool) -> torch.Tensor | None:
    if probability == 0.0 or not training:
        return None
    keep = 1.0 - probability
    return x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep).div_(keep)


class DropPath(nn.Module):
    def __init__(self, probability: float = 0.0) -> None:
        super().__init__()
        self.probability = probability

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = drop_path_mask(x, self.probability, self.training)
        return x if mask is None else x * mask


def _to_f32_nchw(x: torch.Tensor) -> torch.Tensor:

    return x.to(dtype=torch.float32, memory_format=torch.contiguous_format)


def _partition_to_f32(x: torch.Tensor, rows: int, cols: int, window: int) -> torch.Tensor:

    batch, channels = x.shape[0], x.shape[1]
    return (
        x.permute(0, 2, 3, 1)
        .float()
        .reshape(batch, rows, window, cols, window, channels)
        .permute(0, 1, 3, 5, 2, 4)
        .reshape(-1, channels, window, window)
        .contiguous()
    )


def _unpartition_from_f32_cl(
    output_f32: torch.Tensor, batch: int, rows: int, cols: int, channels: int, window: int, out_dtype: torch.dtype
) -> torch.Tensor:

    return (
        output_f32.to(out_dtype)
        .view(batch, rows, cols, channels, window, window)
        .permute(0, 1, 4, 2, 5, 3)
        .reshape(batch, rows * window, cols * window, channels)
        .permute(0, 3, 1, 2)
    )


def _swiglu_act(x: torch.Tensor) -> torch.Tensor:
    value, gate = x.chunk(2, dim=1)
    return value * F.silu(gate)


def _split_proj_cl(projected: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

    v, gate = projected.chunk(2, dim=1)
    return (
        v.contiguous(memory_format=torch.channels_last),
        gate.contiguous(memory_format=torch.channels_last),
    )


def _dual_gate_cat(local_out: torch.Tensor, global_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:

    g = F.silu(gate)
    return torch.cat((local_out * g, global_out * g), dim=1)


def _single_gate_mul(branch_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:

    return branch_out * F.silu(gate)


def _scaled_residual_add(
    residual: torch.Tensor, branch: torch.Tensor, scale: torch.Tensor, drop_mask: torch.Tensor | None
) -> torch.Tensor:
    scaled = branch * scale.view(1, -1, 1, 1)
    return residual + (scaled if drop_mask is None else scaled * drop_mask)


_BLOCK_COMPILE_TARGETS = {
    "_ACTIVE_SWIGLU_FN": _swiglu_act,
    "_ACTIVE_SPLIT_PROJ_CL_FN": _split_proj_cl,
    "_ACTIVE_DUAL_GATE_CAT_FN": _dual_gate_cat,
    "_ACTIVE_SINGLE_GATE_MUL_FN": _single_gate_mul,
    "_ACTIVE_SCALED_RESIDUAL_FN": _scaled_residual_add,
    "_ACTIVE_TO_F32_NCHW_FN": _to_f32_nchw,
    "_ACTIVE_PARTITION_TO_F32_FN": _partition_to_f32,
    "_ACTIVE_UNPARTITION_F32_CL_FN": _unpartition_from_f32_cl,
}
globals().update(_BLOCK_COMPILE_TARGETS)


def enable_compiled_block_gates(mode: str = "default", *, dynamic: bool = False) -> None:

    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
    for name, fn in _BLOCK_COMPILE_TARGETS.items():
        globals()[name] = torch.compile(fn, mode=mode, dynamic=dynamic)


def disable_compiled_block_gates() -> None:

    globals().update(_BLOCK_COMPILE_TARGETS)


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class LayerScale(nn.Module):
    def __init__(self, channels: int, initial_value: float = 1e-2) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.full((channels,), initial_value))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale.view(1, -1, 1, 1)


class ConvSwiGLU(nn.Module):


    def __init__(self, channels: int, dropout: float = 0.0, *, expansion: float = SWIGLU_DEFAULT_EXPANSION) -> None:
        super().__init__()
        if not math.isfinite(expansion) or expansion <= 0:
            raise ValueError("SwiGLU expansion must be finite and positive")
        hidden = 8 * math.ceil(channels * expansion / 8)
        self.hidden_channels = hidden
        self.expand = nn.Conv2d(channels, 2 * hidden, 1)
        self.project = nn.Conv2d(hidden, channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.project(_ACTIVE_SWIGLU_FN(self.expand(x))))


class ParallelSpectralBranch(nn.Module):


    def __init__(
        self,
        channels: int,
        window_size: int | None = None,
        predictor_reduction: int = 16,
        *,
        allow_window_pad: bool = False,
        adaptive_window: bool = False,
        global_reflect_pad: int = 0,
    ) -> None:
        super().__init__()
        self.channels, self.window_size = channels, window_size
        self.allow_window_pad = allow_window_pad
        self.adaptive_window = adaptive_window
        self.global_reflect_pad = global_reflect_pad if window_size is None else 0
        self.filter = SpectralExpertFilter(
            channels,
            predictor_reduction=predictor_reduction,
        )

    @staticmethod
    def _pad_bottom_right(tensor: torch.Tensor, pad_h: int, pad_w: int) -> torch.Tensor:

        height, width = tensor.shape[-2:]
        mode = "reflect" if pad_h < height and pad_w < width else "replicate"
        return F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)

    @staticmethod
    def _resolve_window_size(height: int, width: int, target: int) -> int:
        if height % target == 0 and width % target == 0:
            return target
        for candidate in (8, 6):
            if candidate <= height and candidate <= width and height % candidate == 0 and width % candidate == 0:
                return candidate
        return target

    def _filter_values(
        self,
        values: torch.Tensor,
        context: torch.Tensor,
        *,
        precomputed_projected: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out_dtype = values.dtype
        is_cl = values.is_contiguous(memory_format=torch.channels_last)
        if self.window_size is None:
            out_mem_fmt = torch.channels_last if is_cl else None
            if self.global_reflect_pad > 0:
                height, width = values.shape[-2:]
                pad_h, pad_w = min(self.global_reflect_pad, max(height - 1, 0)), min(self.global_reflect_pad, max(width - 1, 0))
                if pad_h or pad_w:
                    values = F.pad(values, (pad_w, pad_w, pad_h, pad_h), mode="reflect")
                    filtered = self.filter(
                        values, context, precomputed_projected=precomputed_projected,
                        output_dtype=out_dtype, output_memory_format=out_mem_fmt,
                    )
                    return filtered[:, :, pad_h : pad_h + height, pad_w : pad_w + width]
            fft_in = _ACTIVE_TO_F32_NCHW_FN(values) if is_cl else values
            return self.filter(
                fft_in, context, precomputed_projected=precomputed_projected,
                output_dtype=out_dtype, output_memory_format=out_mem_fmt,
            )

        batch, channels, height, width = values.shape
        window = self._resolve_window_size(height, width, self.window_size) if self.adaptive_window else self.window_size
        pad_h, pad_w = (window - height % window) % window, (window - width % window) % window
        if (pad_h or pad_w) and not self.allow_window_pad:
            raise ValueError("local windows never pad: feature dimensions must divide window size")
        if pad_h or pad_w:
            values = self._pad_bottom_right(values, pad_h, pad_w)
            context = self._pad_bottom_right(context, pad_h, pad_w)
            precomputed_projected = None
            is_cl = values.is_contiguous(memory_format=torch.channels_last)
        padded_h, padded_w = values.shape[-2:]
        rows, columns = padded_h // window, padded_w // window

        if is_cl:
            partitioned = _ACTIVE_PARTITION_TO_F32_FN(values, rows, columns, window)
        else:
            partitioned = (
                values.reshape(batch, channels, rows, window, columns, window)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(-1, channels, window, window)
            )
        output = self.filter(
            partitioned, context, context_pool_kernel=window,
            precomputed_projected=precomputed_projected,
            output_dtype=torch.float32 if is_cl else out_dtype,
        )
        if is_cl:
            restored = _ACTIVE_UNPARTITION_F32_CL_FN(output, batch, rows, columns, channels, window, out_dtype)
        else:
            restored = (
                output.view(batch, rows, columns, channels, window, window)
                .permute(0, 3, 1, 4, 2, 5)
                .reshape(batch, channels, padded_h, padded_w)
            )
        return restored[:, :, :height, :width] if (pad_h or pad_w) else restored

    def forward(
        self,
        values: torch.Tensor,
        context: torch.Tensor | None = None,
        *,
        precomputed_projected: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._filter_values(
            values, values if context is None else context, precomputed_projected=precomputed_projected
        )


class ButterFlowBlock(nn.Module):


    def __init__(
        self,
        channels: int,
        window_size: int | None,
        drop_path_probability: float,
        mlp_ratio: float,
        dropout: float,
        *,
        local_reduction: int = 4,
        global_reduction: int = 8,
        allow_window_pad: bool = False,
        adaptive_window: bool = False,
        global_reflect_pad: int = 0,
        ablation: str = "full",
    ) -> None:
        super().__init__()
        self.channels = channels
        self.norm_mixer = LayerNorm2d(channels)
        self.in_proj = nn.Conv2d(channels, 2 * channels, 1)
        self.mixer_dwconv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.input_activation = nn.SiLU()
        use_local = (window_size is not None) and (ablation != "only_global")
        use_global = (ablation != "only_local") or (window_size is None)
        self.local = (
            ParallelSpectralBranch(
                channels, window_size, local_reduction,
                allow_window_pad=allow_window_pad, adaptive_window=adaptive_window,
            )
            if use_local else None
        )
        self.global_branch = (
            ParallelSpectralBranch(
                channels, None, global_reduction,
                allow_window_pad=allow_window_pad, global_reflect_pad=global_reflect_pad,
            )
            if use_global else None
        )
        n_branches = (1 if self.local is not None else 0) + (1 if self.global_branch is not None else 0)
        self.ifft_fusion = nn.Conv2d(channels * n_branches, channels, 1)
        self.mixer_scale = LayerScale(channels)
        self.drop_path = DropPath(drop_path_probability)
        self.norm_ffn = LayerNorm2d(channels)
        self.ffn = ConvSwiGLU(channels, dropout=dropout, expansion=mlp_ratio)
        self.ffn_scale = LayerScale(channels)

    def _add_scaled_branch(self, residual: torch.Tensor, branch: torch.Tensor, scale: LayerScale) -> torch.Tensor:
        if "forward" not in self.drop_path.__dict__:
            mask = drop_path_mask(branch, self.drop_path.probability, self.drop_path.training)
            return _ACTIVE_SCALED_RESIDUAL_FN(residual, branch, scale.scale, mask)
        return residual + self.drop_path(scale(branch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.in_proj(self.norm_mixer(x))
        if projected.is_contiguous(memory_format=torch.channels_last):
            v, gate = _ACTIVE_SPLIT_PROJ_CL_FN(projected)
        else:
            v, gate = projected.chunk(2, dim=1)
        values = self.input_activation(self.mixer_dwconv(v))
        if self.local is not None and self.global_branch is not None:
            if self.local.filter.ablation == "fixed":
                global_out = self.global_branch(values)
                local_out = self.local(values)
                fusion_input = _ACTIVE_DUAL_GATE_CAT_FN(local_out, global_out, gate)
                x = self._add_scaled_branch(x, self.ifft_fusion(fusion_input), self.mixer_scale)
                return self._add_scaled_branch(x, self.ffn(self.norm_ffn(x)), self.ffn_scale)
            lp = self.local.filter.predictor.input_projection
            gp = self.global_branch.filter.predictor.input_projection
            h, w = values.shape[-2:]
            local_win = (
                self.local._resolve_window_size(h, w, self.local.window_size)
                if self.local.adaptive_window else self.local.window_size
            )
            if not lp._forward_hooks and not gp._forward_hooks and h % local_win == 0 and w % local_win == 0:
                fused_proj = F.conv2d(
                    values,
                    torch.cat((lp.weight, gp.weight), dim=0),
                    torch.cat((lp.bias, gp.bias), dim=0),
                )
                loc_proj, glb_proj = fused_proj.split((lp.out_channels, gp.out_channels), dim=1)
            else:
                loc_proj = glb_proj = None
            global_out = self.global_branch(values, precomputed_projected=glb_proj)
            local_out = self.local(values, precomputed_projected=loc_proj)
            fusion_input = _ACTIVE_DUAL_GATE_CAT_FN(local_out, global_out, gate)
        elif self.local is not None:
            fusion_input = _ACTIVE_SINGLE_GATE_MUL_FN(self.local(values), gate)
        else:
            fusion_input = _ACTIVE_SINGLE_GATE_MUL_FN(self.global_branch(values), gate)
        x = self._add_scaled_branch(x, self.ifft_fusion(fusion_input), self.mixer_scale)
        return self._add_scaled_branch(x, self.ffn(self.norm_ffn(x)), self.ffn_scale)


class PatchStem(nn.Sequential):


    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__(
            nn.Conv2d(input_channels, output_channels // 2, 3, stride=2, padding=1),
            LayerNorm2d(output_channels // 2),
            nn.GELU(),
            nn.Conv2d(output_channels // 2, output_channels, 3, stride=2, padding=1),
            LayerNorm2d(output_channels),
        )


class Downsample(nn.Sequential):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__(LayerNorm2d(input_channels), nn.Conv2d(input_channels, output_channels, 2, stride=2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_h, pad_w = x.shape[-2] % 2, x.shape[-1] % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        return super().forward(x)


class ButterFlowStage(nn.Module):
    def __init__(self, blocks: Iterable[nn.Module], gradient_checkpointing: bool) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.gradient_checkpointing = gradient_checkpointing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return x


@dataclass(frozen=True)
class ButterFlowConfig:
    channels: Tuple[int, int, int, int]
    depths: Tuple[int, int, int, int]
    window_sizes: Tuple[int, int, int, int] = (7, 7, 7, 7)
    local_reduction: int = 4
    global_reductions: Tuple[int, int, int, int] = (8, 8, 8, 8)


    drop_path: float = DEFAULT_DROP_PATH


MODEL_CONFIGS = {
    "nano": ButterFlowConfig((48, 96, 192, 384), (3, 3, 12, 3), drop_path=0.10),
    "tiny": ButterFlowConfig((80, 160, 320, 640), (3, 3, 9, 3), drop_path=0.20),
    "small": ButterFlowConfig((96, 192, 384, 768), (3, 3, 12, 3), drop_path=0.40),
}


def build_butterflow_pyramid(
    variant: str,
    drop_path_rate: float,
    dropout: float,
    mlp_ratio: float,
    *,
    gradient_checkpointing: bool = False,
    allow_window_pad: bool = False,
    adaptive_window: bool = False,
    global_reflect_pad: int = 0,
    ablation: str = "full",
) -> Tuple[ButterFlowConfig, PatchStem, nn.ModuleList, nn.ModuleList]:

    if variant not in MODEL_CONFIGS:
        raise ValueError(f"unknown variant {variant!r}; choose one of {tuple(MODEL_CONFIGS)}")
    config = MODEL_CONFIGS[variant]
    stem = PatchStem(3, config.channels[0])
    downsamples = nn.ModuleList(
        [nn.Identity(), *(Downsample(config.channels[i - 1], config.channels[i]) for i in range(1, 4))]
    )
    drop_rates = torch.linspace(0.0, drop_path_rate, sum(config.depths)).tolist()
    stages, cursor = [], 0
    for stage_idx, (channels, depth, window) in enumerate(zip(config.channels, config.depths, config.window_sizes)):
        blocks = [
            ButterFlowBlock(
                channels, window if stage_idx < 3 else None,
                drop_rates[cursor + i], mlp_ratio, dropout,
                local_reduction=config.local_reduction,
                global_reduction=config.global_reductions[stage_idx],
                allow_window_pad=allow_window_pad,
                adaptive_window=adaptive_window,
                global_reflect_pad=global_reflect_pad,
                ablation=ablation,
            )
            for i in range(depth)
        ]
        cursor += depth
        stages.append(ButterFlowStage(blocks, gradient_checkpointing))
    return config, stem, downsamples, nn.ModuleList(stages)


def init_butterflow_weights(root: nn.Module) -> None:

    root.apply(ButterFlowClassifier._init_weights)
    for module in root.modules():
        if isinstance(module, SpatialParameterPredictor):
            module.reset_spectral_prior()


class ButterFlowClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int = 1000,
        variant: str = "nano",
        drop_path_rate: float | None = None,
        dropout: float = 0.0,
        mlp_ratio: float = SWIGLU_DEFAULT_EXPANSION,
        gradient_checkpointing: bool = False,
        use_triton: bool = False,
        range_profile: str = "classification",
        ablation: str = "full",
    ) -> None:
        super().__init__()
        if drop_path_rate is None:
            drop_path_rate = MODEL_CONFIGS[variant].drop_path
        config, self.stem, self.downsamples, self.stages = build_butterflow_pyramid(
            variant, drop_path_rate, dropout, mlp_ratio,
            gradient_checkpointing=gradient_checkpointing,
            ablation=ablation,
        )
        self.variant = variant
        self.num_classes = num_classes
        self.norm = nn.LayerNorm(config.channels[-1], eps=1e-6)
        self.head_dropout = nn.Dropout(dropout)
        self.head = nn.Linear(config.channels[-1], num_classes)
        self.feature_channels = config.channels[-1]
        init_butterflow_weights(self)
        self.assert_padding_policy()
        from .spectral import RANGES, ABLATIONS
        if ablation not in ABLATIONS:
            raise ValueError(ablation)
        self.ablation = ablation
        if range_profile not in RANGES:
            raise ValueError(range_profile)
        spectral_ablation = "full" if ablation in ("only_global", "only_local") else ablation
        for m in self.modules():
            if isinstance(m, SpectralExpertFilter):
                m.profile = range_profile
                m.ablation = spectral_ablation
                if spectral_ablation == "fixed":
                    m.fixed_parameters = nn.Parameter(m.predictor.decoder.bias.detach().reshape(m.channels, 12).clone())
                    del m.predictor
                else:
                    m.predictor.select_outputs(spectral_ablation)
                if use_triton and spectral_ablation not in ("no_upm", "mag_only"):
                    from .fused import fused_mul
                    m.mul = fused_mul

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d) and module.groups == module.in_channels == module.out_channels:
            nn.init.trunc_normal_(module.weight, std=1.0 / math.sqrt(math.prod(module.kernel_size)))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, GroupedLinear)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def assert_padding_policy(self) -> None:
        allowed = {id(m) for m in self.stem.modules()}
        for module in self.modules():
            if isinstance(module, ButterFlowBlock):
                allowed.add(id(module.mixer_dwconv))
        for name, module in self.named_modules():
            if isinstance(module, nn.Conv2d) and any(module.padding) and id(module) not in allowed:
                raise RuntimeError(f"unexpected convolution padding: {name}")

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (224, 224):
            raise ValueError(f"the fixed-resolution ImageNet model requires 224x224 input, got {tuple(x.shape[-2:])}")
        x = self.stem(x)
        for downsample, stage in zip(self.downsamples, self.stages):
            x = stage(downsample(x))
        return self.norm(x.mean(dim=(-2, -1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.head_dropout(self.forward_features(x)))


def build_model(**kwargs) -> ButterFlowClassifier:
    return ButterFlowClassifier(**kwargs)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
