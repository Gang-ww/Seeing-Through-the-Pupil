from __future__ import annotations

import math
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from typing import Dict, Iterable, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_ROUTER_STATE_UPDATES_ENABLED = True
EXPERT_ORDER = ("LP", "HP", "BP")
PREDICTED_LOGIT_COUNT = len(EXPERT_ORDER) - 1
ROUTER_SCOPES = ("local", "global", "bti")

_FREQUENCY_GRID_CACHE_MAXSIZE = 64
_FREQUENCY_GRID_CACHE: "OrderedDict[Tuple[int, int, str, int | None], Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()

_LN2 = math.log(2.0)
_LN16 = math.log(16.0)
_HALF_PI = 0.5 * math.pi
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_CUTOFF_LOW_MIN = 0.005
_CUTOFF_LOW_MAX = 0.65
_CUTOFF_LOW_SPAN = _CUTOFF_LOW_MAX - _CUTOFF_LOW_MIN
_SHAPE_P_MIN = 1.5
_SHAPE_P_MAX = 8.0
_SHAPE_P_SPAN = _SHAPE_P_MAX - _SHAPE_P_MIN


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


@contextmanager
def _disable_router_state_updates():
    global _ROUTER_STATE_UPDATES_ENABLED
    previous = _ROUTER_STATE_UPDATES_ENABLED
    _ROUTER_STATE_UPDATES_ENABLED = False
    try:
        yield
    finally:
        _ROUTER_STATE_UPDATES_ENABLED = previous


def checkpoint_contexts():
    return nullcontext(), _disable_router_state_updates()


def _softmax_with_zero_ref(logits: torch.Tensor) -> torch.Tensor:

    logits_f = logits.float()
    return torch.cat((logits_f, torch.zeros_like(logits_f[..., :1])), dim=-1).softmax(dim=-1)


def _to_dtype_cl(x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:

    return x.to(dtype=out_dtype, memory_format=torch.channels_last)


class SoftmaxRouter(nn.Module):


    def __init__(self, channels: int, *, scope: str = "global") -> None:
        super().__init__()
        if scope not in ROUTER_SCOPES:
            raise ValueError(f"router scope must be one of {ROUTER_SCOPES}")
        self.scope = scope
        self.channels = channels
        self.register_buffer("load_ema", torch.zeros(len(EXPERT_ORDER)))
        self.register_buffer("pending_counts", torch.zeros(len(EXPERT_ORDER)), persistent=False)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 3 or logits.shape[1:] != (self.channels, PREDICTED_LOGIT_COUNT):
            raise ValueError("router logits must be [N,C,2] in LP, HP order")
        weights = _ACTIVE_ROUTER_SOFTMAX_FN(logits)
        if self.training and _ROUTER_STATE_UPDATES_ENABLED:
            with torch.no_grad():
                self.pending_counts.add_(weights.detach().sum(dim=(0, 1)), alpha=1.0 / self.channels)
        return weights

    @torch.no_grad()
    def update_global_load(self, counts: torch.Tensor) -> None:
        shares = counts / counts.sum().clamp_min(1.0)
        self.load_ema.mul_(0.99).add_(shares, alpha=0.01)
        self.pending_counts.zero_()


def _collect_routers(
    model: nn.Module, routers: list[SoftmaxRouter] | None = None
) -> list[SoftmaxRouter]:
    if routers is not None:
        return routers
    return [m for m in model.modules() if isinstance(m, SoftmaxRouter)]


@torch.no_grad()
def synchronize_router_statistics(
    model: nn.Module, distributed: bool, *, routers: list[SoftmaxRouter] | None = None
) -> None:
    routers = _collect_routers(model, routers)
    if not routers:
        return
    counts = torch.stack([r.pending_counts for r in routers])
    if distributed:
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    shares = counts / counts.sum(dim=-1, keepdim=True).clamp_min(1.0)
    load_emas = [r.load_ema for r in routers]
    torch._foreach_mul_(load_emas, 0.99)
    torch._foreach_add_(load_emas, list(shares.unbind(0)), alpha=0.01)
    torch._foreach_zero_([r.pending_counts for r in routers])


@torch.no_grad()
def synchronize_router_ema(
    model: nn.Module, *, routers: list[SoftmaxRouter] | None = None
) -> None:

    routers = _collect_routers(model, routers)
    if not routers:
        return
    loads = torch.stack([r.load_ema for r in routers])
    dist.all_reduce(loads, op=dist.ReduceOp.SUM)
    loads.div_(dist.get_world_size())
    for router, load in zip(routers, loads):
        router.load_ema.copy_(load)


@torch.no_grad()
def get_route_statistics(model: nn.Module) -> Dict[str, object]:
    result: Dict[str, object] = {"expert_order": list(EXPERT_ORDER)}
    for scope in ROUTER_SCOPES:
        routers = [m for m in model.modules() if isinstance(m, SoftmaxRouter) and m.scope == scope]
        if routers:
            weights = torch.stack([r.load_ema / r.load_ema.sum().clamp_min(1e-8) for r in routers])
            result[f"{scope}_softmax"] = {
                "routers": len(routers),
                "mean_weight": weights.mean(0).cpu().tolist(),
                "minimum_weight": weights.min(0).values.cpu().tolist(),
            }
    return result


def _summarize_scalar(tensors: list[torch.Tensor]) -> Dict[str, float]:
    cat = torch.cat(tensors)
    return {
        "mean": round(cat.mean().item(), 4),
        "min": round(cat.min().item(), 4),
        "max": round(cat.max().item(), 4),
    }


def _summarize_phase(
    u_list: list[torch.Tensor], v_list: list[torch.Tensor], raw_list: list[torch.Tensor]
) -> Dict[str, float]:
    cat_u, cat_v = torch.cat(u_list), torch.cat(v_list)
    cat_all = torch.cat((cat_u, cat_v))
    cat_norm = torch.hypot(cat_u, cat_v)
    return {
        "mean": round(cat_all.mean().item(), 4),
        "abs_mean": round(cat_all.abs().mean().item(), 4),
        "abs_max": round(cat_all.abs().max().item(), 4),
        "norm_mean": round(cat_norm.mean().item(), 4),
        "norm_max": round(cat_norm.max().item(), 4),
        "raw_abs_max": round(torch.cat(raw_list).max().item(), 4),
        "min": round(cat_all.min().item(), 4),
        "max": round(cat_all.max().item(), 4),
    }


@torch.no_grad()
def get_spectral_diagnostics(model: nn.Module) -> Dict[str, object]:

    buckets: Dict[str, list[torch.Tensor]] = {
        k: [] for k in (
            "p", "p_rms", "q", "q_rms", "ph_u", "ph_v", "ph_raw", "ph_rms",
            "bti_scale", "bti_q", "bti_q_rms", "bti_u", "bti_v", "bti_raw", "bti_rms",
        )
    }
    for module in model.modules():
        if isinstance(module, SpectralExpertFilter):
            pred = module.predictor
            b = pred.decoder.bias.detach().float().view(module.channels, pred.outputs_per_channel)
            w = pred.decoder.weight.detach().float().view(module.channels, pred.outputs_per_channel, -1)
            if hasattr(pred, 'expand_diagnostics'):
                b, w = pred.expand_diagnostics(b, w)
            buckets["p"].append(_SHAPE_P_MIN + _SHAPE_P_SPAN * b[:, 6].sigmoid())
            buckets["p_rms"].append(w[:, 6].square().mean().sqrt())
            buckets["q"].append(0.5 * torch.exp(_LN16 * b[:, 7].sigmoid()))
            buckets["q_rms"].append(w[:, 7].square().mean().sqrt())
            buckets["ph_u"].append(_HALF_PI * (b[:, 8] * _INV_SQRT2).tanh())
            buckets["ph_v"].append(_HALF_PI * (b[:, 9] * _INV_SQRT2).tanh())
            buckets["ph_raw"].append(b[:, 8:10].abs())
            buckets["ph_rms"].append(w[:, 8:10].square().mean().sqrt())
        elif isinstance(module, DynamicIsotropicBTI):
            buckets["bti_scale"].append(module.scale.detach().float())
            pred = module.predictor
            b = pred.decoder.bias.detach().float().view(module.channels, pred.outputs_per_channel)
            w = pred.decoder.weight.detach().float().view(module.channels, pred.outputs_per_channel, -1)
            if hasattr(pred, 'expand_diagnostics'):
                b, w = pred.expand_diagnostics(b, w)
            buckets["bti_q"].append(0.5 * torch.exp(_LN16 * b[:, 3].sigmoid()))
            buckets["bti_q_rms"].append(w[:, 3].square().mean().sqrt())
            buckets["bti_u"].append(_HALF_PI * (b[:, 4] * _INV_SQRT2).tanh())
            buckets["bti_v"].append(_HALF_PI * (b[:, 5] * _INV_SQRT2).tanh())
            buckets["bti_raw"].append(b[:, 4:6].abs())
            buckets["bti_rms"].append(w[:, 4:6].square().mean().sqrt())

    diagnostics: Dict[str, object] = {}
    if buckets["p"]:
        diagnostics["dynamic_p_center"] = _summarize_scalar(buckets["p"])
        diagnostics["dynamic_p_weight_rms"] = round(torch.stack(buckets["p_rms"]).mean().item(), 5)
    if buckets["q"]:
        diagnostics["tail_q_center"] = _summarize_scalar(buckets["q"])
        diagnostics["tail_q_weight_rms"] = round(torch.stack(buckets["q_rms"]).mean().item(), 5)
    if buckets["ph_u"]:
        diagnostics["phase_vector_center"] = _summarize_phase(buckets["ph_u"], buckets["ph_v"], buckets["ph_raw"])
        diagnostics["phase_vector_weight_rms"] = round(torch.stack(buckets["ph_rms"]).mean().item(), 5)
    if buckets["bti_scale"]:
        cat = torch.cat(buckets["bti_scale"])
        diagnostics["bti_scale"] = {"mean": round(cat.mean().item(), 4), "abs_max": round(cat.abs().max().item(), 4)}
    if buckets["bti_q"]:
        diagnostics["bti_tail_q_center"] = _summarize_scalar(buckets["bti_q"])
        diagnostics["bti_tail_q_weight_rms"] = round(torch.stack(buckets["bti_q_rms"]).mean().item(), 5)
    if buckets["bti_u"]:
        diagnostics["bti_phase_vector_center"] = _summarize_phase(buckets["bti_u"], buckets["bti_v"], buckets["bti_raw"])
        diagnostics["bti_phase_vector_weight_rms"] = round(torch.stack(buckets["bti_rms"]).mean().item(), 5)
    return diagnostics


def butterworth_lowpass(log_distance: torch.Tensor, order: torch.Tensor) -> torch.Tensor:

    return torch.sigmoid(-2.0 * order * log_distance)


def generalized_butterworth_lowpass(
    log_distance: torch.Tensor, order: torch.Tensor, tail_q: torch.Tensor
) -> torch.Tensor:

    log_c = torch.expm1(_LN2 / tail_q).log()
    return torch.exp(-tail_q * F.softplus(log_c + 2.0 * order * log_distance))


def _super_ellipse_q_lowpass(
    log_abs_u: torch.Tensor,
    log_abs_v: torch.Tensor,
    log_cu: torch.Tensor,
    log_cv: torch.Tensor,
    shape: torch.Tensor,
    inv_shape: torch.Tensor,
    two_order: torch.Tensor,
    tail_q: torch.Tensor,
    log_c: torch.Tensor,
    eps: float,
) -> torch.Tensor:

    scaled_u = shape * (log_abs_u - log_cu)
    scaled_v = shape * (log_abs_v - log_cv)
    maximum = torch.maximum(scaled_u, scaled_v)
    minimum = torch.minimum(scaled_u, scaled_v)
    log_distance = (maximum + torch.log1p(torch.exp(minimum - maximum) + eps)) * inv_shape
    return torch.exp(-tail_q * F.softplus(log_c + two_order * log_distance))


def _pair_real_fft_boundary(tensor: torch.Tensor, even_width: bool, sign: float) -> torch.Tensor:

    width_r = tensor.shape[-1]
    col0 = tensor[..., 0]
    paired0 = 0.5 * (col0 + sign * col0.flip(-1).roll(1, dims=-1))
    if not even_width:
        return paired0.unsqueeze(-1) if width_r == 1 else torch.cat((paired0.unsqueeze(-1), tensor[..., 1:]), dim=-1)
    col_last = tensor[..., -1]
    paired_last = 0.5 * (col_last + sign * col_last.flip(-1).roll(1, dims=-1))
    if width_r == 2:
        return torch.stack((paired0, paired_last), dim=-1)
    return torch.cat((paired0.unsqueeze(-1), tensor[..., 1:-1], paired_last.unsqueeze(-1)), dim=-1)


def _build_complex_response(
    low_narrow: torch.Tensor,
    low_wide: torch.Tensor,
    route: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    du: torch.Tensor,
    dv: torch.Tensor,
    phase_u_raw: torch.Tensor,
    phase_v_raw: torch.Tensor,
    even_width: bool,
    eps: float,
    *,
    use_upm: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:

    amplitude = _pair_real_fft_boundary(
        SpectralExpertFilter.mix_experts(low_narrow, low_wide, route), even_width, 1.0
    )
    if not use_upm:
        return amplitude, torch.zeros_like(amplitude)
    phase_inner = _INV_SQRT2 * (
        phase_u_raw * torch.tanh((2.0 * u) / (du + eps))
        + phase_v_raw * torch.tanh((2.0 * v) / (dv + eps))
    )
    phase = _pair_real_fft_boundary(_HALF_PI * torch.tanh(phase_inner), even_width, -1.0)
    return amplitude * phase.cos(), amplitude * phase.sin()


def _complex_mul_ri(spec_ri: torch.Tensor, mask_re: torch.Tensor, mask_im: torch.Tensor) -> torch.Tensor:
    spec_re, spec_im = spec_ri.unbind(-1)
    return torch.stack((spec_re * mask_re - spec_im * mask_im, spec_re * mask_im + spec_im * mask_re), dim=-1)


def _compute_spectral_mask(
    parameters: torch.Tensor,
    route: torch.Tensor,
    gx: torch.Tensor,
    gy: torch.Tensor,
    even_width: bool,
    *,
    use_upm: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:

    raw = parameters.float()
    dlu, dlv, bwu, bwv = raw[:, :, :4].sigmoid().unbind(2)
    theta, order, shape, tail_q, phase_u_raw, phase_v_raw = raw[:, :, 4:10].unbind(2)
    eps = 1e-6
    dlu = _CUTOFF_LOW_MIN + _CUTOFF_LOW_SPAN * dlu
    dlv = _CUTOFF_LOW_MIN + _CUTOFF_LOW_SPAN * dlv
    dhu = dlu + (1.0 - dlu) * bwu
    dhv = dlv + (1.0 - dlv) * bwv
    theta = (theta.sigmoid() - 0.5) * math.pi
    two_order = 1.0 + 11.0 * order.sigmoid()
    shape = _SHAPE_P_MIN + _SHAPE_P_SPAN * shape.sigmoid()
    inv_shape = shape.reciprocal()
    tail_q = 0.5 * torch.exp(_LN16 * tail_q.sigmoid())
    log_c = torch.expm1(_LN2 / tail_q).log()

    cosine, sine = theta.cos(), theta.sin()
    rotated_u = gx * cosine + gy * sine
    rotated_v = gy * cosine - gx * sine
    log_abs_u = 0.5 * (rotated_u.square() + 1e-10).log()
    log_abs_v = 0.5 * (rotated_v.square() + 1e-10).log()

    low_narrow = _super_ellipse_q_lowpass(
        log_abs_u, log_abs_v, (dlu + eps).log(), (dlv + eps).log(),
        shape, inv_shape, two_order, tail_q, log_c, eps,
    )
    low_wide = _super_ellipse_q_lowpass(
        log_abs_u, log_abs_v, (dhu + eps).log(), (dhv + eps).log(),
        shape, inv_shape, two_order, tail_q, log_c, eps,
    )
    return _build_complex_response(
        low_narrow, low_wide, route, rotated_u, rotated_v, dhu, dhv,
        phase_u_raw, phase_v_raw, even_width, eps,
        use_upm=use_upm,
    )


def _apply_complex_spectral_mask(
    spec_ri: torch.Tensor,
    parameters: torch.Tensor,
    route: torch.Tensor,
    gx: torch.Tensor,
    gy: torch.Tensor,
    even_width: bool,
) -> torch.Tensor:

    return _complex_mul_ri(spec_ri, *_compute_spectral_mask(parameters, route, gx, gy, even_width))


def _compute_isotropic_spectral_mask(
    parameters: torch.Tensor,
    route: torch.Tensor,
    gx: torch.Tensor,
    gy: torch.Tensor,
    even_width: bool,
    *,
    use_upm: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:

    raw = parameters.float()
    dl, bw = raw[:, :, :2].sigmoid().unbind(2)
    order, tail_q, phase_u_raw, phase_v_raw = raw[:, :, 2:6].unbind(2)
    eps = 1e-6
    dl = _CUTOFF_LOW_MIN + _CUTOFF_LOW_SPAN * dl
    dh = dl + (1.0 - dl) * bw
    order = 0.5 + 5.5 * order.sigmoid()
    tail_q = 0.5 * torch.exp(_LN16 * tail_q.sigmoid())

    log_radius = 0.5 * (gx.square() + gy.square() + 1e-10).log()
    low_narrow = generalized_butterworth_lowpass(log_radius - (dl + eps).log(), order, tail_q)
    low_wide = generalized_butterworth_lowpass(log_radius - (dh + eps).log(), order, tail_q)
    return _build_complex_response(
        low_narrow, low_wide, route, gx, gy, dh, dh, phase_u_raw, phase_v_raw, even_width, eps,
        use_upm=use_upm,
    )


def _apply_isotropic_complex_spectral_mask(
    spec_ri: torch.Tensor,
    parameters: torch.Tensor,
    route: torch.Tensor,
    gx: torch.Tensor,
    gy: torch.Tensor,
    even_width: bool,
) -> torch.Tensor:

    return _complex_mul_ri(spec_ri, *_compute_isotropic_spectral_mask(parameters, route, gx, gy, even_width))


class _RFFT2NoSave(torch.autograd.Function):


    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.hw = (x.shape[-2], x.shape[-1])
        return torch.fft.rfft2(x, dim=(-2, -1))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        h, w = ctx.hw
        grad = grad_output.clone()
        grad[..., 1:(-1 if w % 2 == 0 else None)].mul_(0.5)
        return torch.fft.irfft2(grad, s=(h, w), dim=(-2, -1), norm="forward")


def _rfft2_no_save(x: torch.Tensor) -> torch.Tensor:

    return _RFFT2NoSave.apply(x) if (torch.is_grad_enabled() and x.requires_grad) else torch.fft.rfft2(x, dim=(-2, -1))


def _silu_global_pool(projected: torch.Tensor) -> torch.Tensor:
    return F.silu(projected.float()).mean(dim=(-2, -1), keepdim=True)


def _silu_window_pool(projected: torch.Tensor, pool_kernel: int) -> torch.Tensor:
    b, c, h, w = projected.shape
    return (
        F.silu(projected.float())
        .reshape(b, c, h // pool_kernel, pool_kernel, w // pool_kernel, pool_kernel)
        .mean(dim=(3, 5))
    )


def _bti_post_gate(filtered: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    return F.silu(filtered) * gate_logits.sigmoid().to(filtered.dtype)


def _bti_residual_add(latent_map: torch.Tensor, mixed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return latent_map + mixed * scale.view(1, -1, 1, 1)


_COMPILE_TARGETS = {
    "_ACTIVE_MASK_FN": _compute_spectral_mask,
    "_ACTIVE_APPLY_MASK_FN": _apply_complex_spectral_mask,
    "_ACTIVE_ISOTROPIC_MASK_FN": _compute_isotropic_spectral_mask,
    "_ACTIVE_APPLY_ISOTROPIC_MASK_FN": _apply_isotropic_complex_spectral_mask,
    "_ACTIVE_SILU_GLOBAL_POOL_FN": _silu_global_pool,
    "_ACTIVE_SILU_WINDOW_POOL_FN": _silu_window_pool,
    "_ACTIVE_BTI_POST_GATE_FN": _bti_post_gate,
    "_ACTIVE_BTI_RESIDUAL_ADD_FN": _bti_residual_add,
    "_ACTIVE_ROUTER_SOFTMAX_FN": _softmax_with_zero_ref,
    "_ACTIVE_TO_DTYPE_CL_FN": _to_dtype_cl,
}
globals().update(_COMPILE_TARGETS)


def enable_compiled_spectral_mask(mode: str = "default", *, dynamic: bool = False) -> None:

    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
    for name, fn in _COMPILE_TARGETS.items():
        globals()[name] = torch.compile(fn, mode=mode, dynamic=dynamic)


def disable_compiled_spectral_mask() -> None:

    globals().update(_COMPILE_TARGETS)


class GroupedLinear(nn.Module):


    def __init__(self, groups: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.groups, self.in_features, self.out_features = groups, in_features, out_features
        self.weight = nn.Parameter(torch.empty(groups, out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(groups, out_features))
        nn.init.trunc_normal_(self.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            torch.baddbmm(self.bias.unsqueeze(1), x.transpose(0, 1), self.weight.transpose(1, 2))
            .transpose(0, 1)
            .contiguous()
        )


class SpatialParameterPredictor(nn.Module):


    parameters_per_channel = 10
    outputs_per_channel = parameters_per_channel + PREDICTED_LOGIT_COUNT
    use_grouped_decoder = True
    decoder_group_size = 8
    decoder_group_latent = 8

    def __init__(
        self, channels: int, reduction: int = 16, *, hidden_channels: int | None = None
    ) -> None:
        super().__init__()
        self.channels = channels
        hidden = max(1, channels // reduction) if hidden_channels is None else hidden_channels
        if not isinstance(hidden, int) or hidden < 1:
            raise ValueError("predictor hidden_channels must be a positive integer")
        self.hidden_channels = hidden
        self.input_projection = nn.Conv2d(channels, hidden, kernel_size=1)
        if self.use_grouped_decoder:
            num_groups = channels // self.decoder_group_size if channels % self.decoder_group_size == 0 else 1
            self.decoder_groups = num_groups
            self.decoder_expand = nn.Linear(hidden, num_groups * self.decoder_group_latent)
            self.decoder = GroupedLinear(
                num_groups, self.decoder_group_latent, (channels // num_groups) * self.outputs_per_channel
            )
        else:
            self.decoder_groups = 1
            self.decoder_expand = None
            self.decoder = nn.Conv2d(hidden, channels * self.outputs_per_channel, kernel_size=1)
        self.reset_spectral_prior()

    def reset_spectral_prior(self) -> None:
        with torch.no_grad():
            bias = self.decoder.bias.view(self.channels, self.outputs_per_channel)
            weight = self.decoder.weight.view(self.channels, self.outputs_per_channel, -1)

            bias.zero_()
            bias[:, :2] = _logit((0.16 - _CUTOFF_LOW_MIN) / _CUTOFF_LOW_SPAN)
            bias[:, 2:4] = _logit((0.32 - 0.16) / (1.0 - 0.16))
            bias[:, 6] = _logit((2.0 - _SHAPE_P_MIN) / _SHAPE_P_SPAN)
            bias[:, 7] = _logit(math.log(2.0) / _LN16)
            weight[:, 6:10].zero_()

    def encode(
        self,
        context: torch.Tensor,
        *,
        pool_kernel: int | None = None,
        precomputed_projected: torch.Tensor | None = None,
    ) -> torch.Tensor:
        projected = self.input_projection(context) if precomputed_projected is None else precomputed_projected
        with torch.autocast(device_type=context.device.type, enabled=False):
            if pool_kernel is not None:
                return _ACTIVE_SILU_WINDOW_POOL_FN(projected, pool_kernel)
            return _ACTIVE_SILU_GLOBAL_POOL_FN(projected)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        batch = latent.shape[0]
        if not self.use_grouped_decoder:
            return self.decoder(latent.float()).view(batch, self.channels, self.outputs_per_channel, 1, 1)
        z0 = latent.float().reshape(batch, self.hidden_channels)
        features = F.silu(self.decoder_expand(z0)).view(batch, self.decoder_groups, self.decoder_group_latent)
        return self.decoder(features).reshape(batch, self.channels, self.outputs_per_channel, 1, 1)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        latent = self.encode(context)
        with torch.autocast(device_type=context.device.type, enabled=False):
            return self.decode(latent)


class IsotropicParameterPredictor(SpatialParameterPredictor):


    parameters_per_channel = 6
    outputs_per_channel = parameters_per_channel + PREDICTED_LOGIT_COUNT
    use_grouped_decoder = False

    def reset_spectral_prior(self) -> None:
        with torch.no_grad():
            bias = self.decoder.bias.view(self.channels, self.outputs_per_channel)
            weight = self.decoder.weight.view(self.channels, self.outputs_per_channel, -1)

            bias.zero_()
            bias[:, 0] = _logit((0.30 - _CUTOFF_LOW_MIN) / _CUTOFF_LOW_SPAN)
            bias[:, 1] = _logit((0.52 - 0.30) / (1.0 - 0.30))
            bias[:, 2] = _logit((1.5 - 0.5) / 5.5)
            bias[:, 3] = _logit(math.log(2.0) / _LN16)
            weight[:, 3:6].zero_()


class DynamicIsotropicBTI(nn.Module):


    def __init__(self, channels: int, predictor_reduction: int = 2, *, initial_scale: float = 1.0) -> None:
        super().__init__()
        self.channels = channels
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.predictor = IsotropicParameterPredictor(channels, reduction=predictor_reduction)
        self.router = SoftmaxRouter(channels, scope="bti")
        self.spatial_gate = nn.Conv2d(channels, channels, 1)
        self.out_proj = nn.Conv2d(channels, channels, 1)
        self.scale = nn.Parameter(torch.full((channels,), initial_scale))

    def _mask(self, parameters: torch.Tensor, route: torch.Tensor, height: int, width: int) -> Tuple[torch.Tensor, torch.Tensor]:
        gx, gy = SpectralExpertFilter._frequency_grid(height, width, parameters.device)
        return _ACTIVE_ISOTROPIC_MASK_FN(parameters, route, gx, gy, width % 2 == 0)

    def forward(self, latent_map: torch.Tensor) -> torch.Tensor:
        height, width = latent_map.shape[-2:]
        normed = self.norm(latent_map.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        with torch.autocast(device_type=latent_map.device.type, enabled=False):
            normed_f32 = normed.to(dtype=torch.float32, memory_format=torch.contiguous_format)
            prediction = self.predictor(normed_f32)
            n_param = self.predictor.parameters_per_channel
            parameters, logits = prediction[:, :, :n_param], prediction[:, :, n_param:, 0, 0]
            route = self.router(logits)
            spec_ri = torch.view_as_real(_rfft2_no_save(normed_f32))
            gx, gy = SpectralExpertFilter._frequency_grid(height, width, parameters.device)
            filtered_ri = _ACTIVE_APPLY_ISOTROPIC_MASK_FN(spec_ri, parameters, route, gx, gy, width % 2 == 0)
            filtered = torch.fft.irfft2(torch.view_as_complex(filtered_ri), s=(height, width), dim=(-2, -1))
        filtered = filtered.to(latent_map.dtype)
        mixed = self.out_proj(_ACTIVE_BTI_POST_GATE_FN(filtered, self.spatial_gate(filtered)))
        return _ACTIVE_BTI_RESIDUAL_ADD_FN(latent_map, mixed, self.scale)


class SpectralExpertFilter(nn.Module):


    def __init__(
        self,
        channels: int,
        predictor_reduction: int = 16,
        *,
        routing_scope: str = "global",
        use_bti: bool = False,
        bti_reduction: int = 2,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.routing_scope = routing_scope
        self.predictor = SpatialParameterPredictor(channels, reduction=predictor_reduction)
        self.bti = (
            DynamicIsotropicBTI(self.predictor.hidden_channels, predictor_reduction=bti_reduction)
            if use_bti else None
        )
        self.router = SoftmaxRouter(channels, scope=routing_scope)

    @staticmethod
    def _symmetrize_real_fft_boundary(mask: torch.Tensor, even_width: bool) -> torch.Tensor:
        return _pair_real_fft_boundary(mask, even_width, 1.0)

    @staticmethod
    def _antisymmetrize_real_fft_boundary(phase: torch.Tensor, even_width: bool) -> torch.Tensor:
        return _pair_real_fft_boundary(phase, even_width, -1.0)

    @staticmethod
    def mix_experts(low_narrow: torch.Tensor, low_wide: torch.Tensor, route: torch.Tensor) -> torch.Tensor:

        low, high, band = (w[..., None, None] for w in route.float().unbind(-1))
        high_pass = 1.0 - low_narrow
        return low * low_wide + high * high_pass + band * (high_pass * low_wide)

    @staticmethod
    def _frequency_grid(height: int, width: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:

        key = (height, width, device.type, device.index)
        cached = _FREQUENCY_GRID_CACHE.get(key)
        if cached is not None:
            _FREQUENCY_GRID_CACHE.move_to_end(key)
            return cached
        with torch.inference_mode(False):
            fy = torch.fft.fftfreq(height, device=device, dtype=torch.float32)
            fx = torch.fft.rfftfreq(width, device=device, dtype=torch.float32)
            gy, gx = torch.meshgrid(fy, fx, indexing="ij")
            grid = (gx.view(1, 1, height, -1), gy.view(1, 1, height, -1))
        _FREQUENCY_GRID_CACHE[key] = grid
        if len(_FREQUENCY_GRID_CACHE) > _FREQUENCY_GRID_CACHE_MAXSIZE:
            _FREQUENCY_GRID_CACHE.popitem(last=False)
        return grid

    def _mask(self, parameters: torch.Tensor, route: torch.Tensor, height: int, width: int) -> Tuple[torch.Tensor, torch.Tensor]:
        gx, gy = self._frequency_grid(height, width, parameters.device)
        return _ACTIVE_MASK_FN(parameters, route, gx, gy, width % 2 == 0)

    def forward(
        self,
        values: torch.Tensor,
        parameter_context: torch.Tensor,
        *,
        context_pool_kernel: int | None = None,
        precomputed_projected: torch.Tensor | None = None,
        output_dtype: torch.dtype | None = None,
        output_memory_format: torch.memory_format | None = None,
    ) -> torch.Tensor:
        height, width = values.shape[-2:]
        out_dtype = values.dtype if output_dtype is None else output_dtype
        latent = self.predictor.encode(
            parameter_context,
            pool_kernel=context_pool_kernel,
            precomputed_projected=precomputed_projected,
        )
        with torch.autocast(device_type=values.device.type, enabled=False):
            if context_pool_kernel is not None:
                latent_map = self.bti(latent) if self.bti is not None else latent
                latent = latent_map.permute(0, 2, 3, 1).reshape(-1, self.predictor.hidden_channels)
            prediction = self.predictor.decode(latent)
            n_param = self.predictor.parameters_per_channel
            parameters, logits = prediction[:, :, :n_param], prediction[:, :, n_param:, 0, 0]
            route = self.router(logits)
            values_f32 = (
                values if (values.dtype == torch.float32 and values.is_contiguous())
                else values.to(dtype=torch.float32, memory_format=torch.contiguous_format)
            )
            spec_ri = torch.view_as_real(_rfft2_no_save(values_f32))
            gx, gy = self._frequency_grid(height, width, parameters.device)
            filtered_ri = _ACTIVE_APPLY_MASK_FN(spec_ri, parameters, route, gx, gy, width % 2 == 0)
            filtered = torch.fft.irfft2(torch.view_as_complex(filtered_ri), s=(height, width), dim=(-2, -1))
            if output_memory_format is torch.channels_last:
                return _ACTIVE_TO_DTYPE_CL_FN(filtered, out_dtype)
            if output_memory_format is not None:
                return filtered.to(dtype=out_dtype, memory_format=output_memory_format)
            return filtered if filtered.dtype == out_dtype else filtered.to(out_dtype)
