from __future__ import annotations

import math
from collections import OrderedDict
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_FREQUENCY_GRID_CACHE_MAXSIZE = 64
_FREQUENCY_GRID_CACHE: "OrderedDict[Tuple[int, int, str, int | None], Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()

def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _to_dtype_cl(x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:

    return x.to(dtype=out_dtype, memory_format=torch.channels_last)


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


RANGES = {
    "classification": ((.005,.65),(1.5,8.),(.5,6.),(.5,8.),(0.,2.)),
    "dense": ((.002,.75),(1.5,12.),(.5,8.),(.4,10.),(0.,2.)),
    "pan": ((.005,.75),(1.5,10.),(.5,6.),(.4,10.),(0.,2.5)),
}

def bounded(t,i,profile):
    lo,hi = RANGES["classification"][i]
    left,right = RANGES[profile][i]
    if i==3:
        lo,hi,left,right = map(math.log,(lo,hi,left,right))
    s=t.sigmoid()
    y=lo+(hi-lo)*s

    if left<lo:
        y=y-(lo-left)*F.relu(1-20*s).square()
    if right>hi:
        y=y+(right-hi)*F.relu(20*s-19).square()
    return y.exp() if i==3 else y

ABLATIONS = ("full", "fixed", "phase_only", "mag_only", "isotropic", "std_bw", "no_bernstein", "no_p", "no_q", "only_global", "only_local")
ACTIVE = {
    "full": tuple(range(12)),
    "only_global": tuple(range(12)),
    "only_local": tuple(range(12)),
    "fixed": tuple(range(12)),
    "phase_only": (9, 10, 11),
    "mag_only": (0, 1, 2, 3, 4, 5, 6, 7, 8),
    "no_upm": (0, 1, 2, 3, 4, 5, 6, 7, 8),
    "isotropic": (0, 4, 5, 6, 7, 8, 9, 10, 11),
    "std_bw": (0, 1, 2, 4, 6, 7, 8, 9, 10, 11),
    "standard_butterworth": (0, 1, 2, 4, 6, 7, 8, 9, 10, 11),
    "no_bernstein": (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11),
    "no_p": (0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11),
    "no_q": (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11),
}


def unpack(raw, ablation):

    if ablation in ("no_upm", "mag_only"):
        return torch.cat((raw, torch.zeros_like(raw[:, :, :3])), dim=2)
    if ablation == "phase_only":
        return torch.cat((torch.zeros_like(raw[:, :, :1]).expand(-1, -1, 9, *raw.shape[3:]), raw), dim=2)
    if ablation == "isotropic":
        zero = torch.zeros_like(raw[:, :, :1])

        return torch.cat((raw[:, :, :1], raw[:, :, :1], zero, zero, raw[:, :, 1:]), dim=2)
    if ablation in ("standard_butterworth", "std_bw"):
        zero = torch.zeros_like(raw[:, :, :1])
        return torch.cat((raw[:,:,:3],zero,raw[:,:,3:4],zero,raw[:,:,4:]),dim=2)
    if ablation == "no_bernstein":
        zero = torch.zeros_like(raw[:, :, :1])

        return torch.cat((raw[:, :, :7], zero, raw[:, :, 7:]), dim=2)
    if ablation == "no_p":
        zero = torch.zeros_like(raw[:, :, :1])
        return torch.cat((raw[:, :, :3], zero, raw[:, :, 3:]), dim=2)
    if ablation == "no_q":
        zero = torch.zeros_like(raw[:, :, :1])
        return torch.cat((raw[:, :, :5], zero, raw[:, :, 5:]), dim=2)
    return raw


def decode(raw,profile,ablation="full"):
    raw = unpack(raw, ablation)
    du,dv,angle,p,n,q,gl,gm,gh,bu,bv,alpha=raw.unbind(2)
    if ablation == "phase_only":
        du_v = torch.full_like(du, 0.22)
        zero = torch.zeros_like(angle)
        one = torch.ones_like(gl)
        two = torch.full_like(p, 2.0)
        return (du_v, du_v, zero, two, one, one, one, one, one, bu, bv, alpha)
    if ablation == "isotropic":
        du_v = bounded(du, 0, profile)
        return (
            du_v, du_v, torch.zeros_like(angle), torch.full_like(p, 2.0),
            bounded(n, 2, profile), bounded(q, 3, profile),
            bounded(gl, 4, profile), bounded(gm, 4, profile), bounded(gh, 4, profile),
            bu, bv, alpha,
        )
    if ablation in ("standard_butterworth", "std_bw"):
        shape, tail = torch.full_like(p,2.), torch.ones_like(q)
    elif ablation == "no_p":
        shape, tail = torch.full_like(p,2.), bounded(q,3,profile)
    elif ablation == "no_q":
        shape, tail = bounded(p,1,profile), torch.ones_like(q)
    else:
        shape, tail = bounded(p,1,profile), bounded(q,3,profile)
    gl_v = bounded(gl, 4, profile)
    gh_v = bounded(gh, 4, profile)
    gm_v = 0.5 * (gl_v + gh_v) if ablation == "no_bernstein" else bounded(gm, 4, profile)
    return (bounded(du,0,profile),bounded(dv,0,profile),angle,shape,
            bounded(n,2,profile),tail,gl_v,gm_v,gh_v,bu,bv,alpha)

def response(raw,u,v,even,profile="classification",ablation="full"):
    du,dv,angle,shape,n,tail,gl,gm,gh,bu,bv,alpha=decode(raw.float(),profile,ablation)
    if ablation == "phase_only":
        x = u / du
        y = v / dv
        phi = -2*alpha*torch.atan(bu*x+bv*y)
        return torch.ones_like(phi), _pair_real_fft_boundary(phi,even,-1.)
    if ablation == "isotropic":
        x = u / du
        y = v / du
    else:
        co,si = angle.cos(),angle.sin()
        x = (co*u+si*v)/du
        y = (co*v-si*u)/dv

    lx = shape*x.abs().clamp_min(1e-12).log()
    ly = shape*y.abs().clamp_min(1e-12).log()
    logr = torch.logaddexp(lx,ly)/shape
    t = torch.expm1(math.log(2)/tail).log()+(2*n)*logr
    low = torch.exp(-tail*F.softplus(t))
    high = 1-low
    if ablation == "no_bernstein":
        amp = gl*low + gh*high
    else:
        amp = gl*low.square()+2*gm*low*high+gh*high.square()
    if ablation in ("no_upm", "mag_only"):
        return _pair_real_fft_boundary(amp,even,1.), None
    phi = -2*alpha*torch.atan(bu*x+bv*y)
    return _pair_real_fft_boundary(amp,even,1.), _pair_real_fft_boundary(phi,even,-1.)


def native_mul(z,a,p):
    x,y = z.unbind(-1)
    c,s = a*p.cos(),a*p.sin()
    return torch.stack((x*c-y*s,x*s+y*c),-1)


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


_COMPILE_TARGETS = {
    "_ACTIVE_SILU_GLOBAL_POOL_FN": _silu_global_pool,
    "_ACTIVE_SILU_WINDOW_POOL_FN": _silu_window_pool,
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

    parameters_per_channel = outputs_per_channel = 12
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
        self.pool_norm = nn.LayerNorm(hidden, eps=1e-6)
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
            bias[:,0] = _logit((.20-.005)/.645)
            bias[:,1] = _logit((.24-.005)/.645)
            bias[:,3] = math.log(.5/6)
            bias[:,5] = math.log(1/3)
            gains = bias.new_tensor([[1.,.8,.4],[.4,.8,1.],[.4,1.2,.4],[1.,.6,1.]])
            idx = torch.arange(self.channels, device=bias.device)
            bias[:,6:9] = torch.logit(gains[idx%4]/2)
            angles = idx*math.pi/self.channels
            bias[:,9], bias[:,10] = angles.cos(), angles.sin()
            weight[:,[3,5,11]] = 0

    def select_outputs(self, ablation):

        if ablation == "full":
            return
        keep = list(ACTIVE[ablation])
        c, g = self.channels, self.decoder_groups
        w = self.decoder.weight.detach().reshape(c,12,-1)[:,keep,:]
        b = self.decoder.bias.detach().reshape(c,12)[:,keep]
        self.parameters_per_channel = self.outputs_per_channel = len(keep)
        self.decoder.out_features = (c//g)*len(keep)
        self.decoder.weight = nn.Parameter(w.reshape(g,-1,w.size(-1)).contiguous())
        self.decoder.bias = nn.Parameter(b.reshape(g,-1).contiguous())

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
        z0 = self.pool_norm(latent.float().reshape(batch, self.hidden_channels))
        features = F.silu(self.decoder_expand(z0)).view(batch, self.decoder_groups, self.decoder_group_latent)
        return self.decoder(features).reshape(batch, self.channels, self.outputs_per_channel, 1, 1)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        latent = self.encode(context)
        with torch.autocast(device_type=context.device.type, enabled=False):
            return self.decode(latent)


class SpectralExpertFilter(nn.Module):


    def __init__(
        self,
        channels: int,
        predictor_reduction: int = 16,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.predictor = SpatialParameterPredictor(channels, reduction=predictor_reduction)
        self.profile = "classification"
        self.ablation = "full"
        self.mul = native_mul

    @staticmethod
    def _symmetrize_real_fft_boundary(mask: torch.Tensor, even_width: bool) -> torch.Tensor:
        return _pair_real_fft_boundary(mask, even_width, 1.0)

    @staticmethod
    def _antisymmetrize_real_fft_boundary(phase: torch.Tensor, even_width: bool) -> torch.Tensor:
        return _pair_real_fft_boundary(phase, even_width, -1.0)

    @staticmethod
    def _frequency_grid(height: int, width: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:

        key = (height, width, device.type, device.index)
        cached = _FREQUENCY_GRID_CACHE.get(key)
        if cached is not None:
            if not torch.compiler.is_compiling():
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
        if self.ablation != "fixed":
            latent = self.predictor.encode(
                parameter_context, pool_kernel=context_pool_kernel,
                precomputed_projected=precomputed_projected,
            )
        with torch.autocast(device_type=values.device.type, enabled=False):
            if self.ablation == "fixed":
                parameters = self.fixed_parameters.view(1, self.channels, 12, 1, 1).expand(values.shape[0], -1, -1, -1, -1)
            else:
                if context_pool_kernel is not None:
                    latent = latent.permute(0, 2, 3, 1).reshape(-1, self.predictor.hidden_channels)
                parameters = self.predictor.decode(latent)
            values_f32 = (
                values if (values.dtype == torch.float32 and values.is_contiguous())
                else values.to(dtype=torch.float32, memory_format=torch.contiguous_format)
            )
            spec_ri = torch.view_as_real(_rfft2_no_save(values_f32))
            gx, gy = self._frequency_grid(height, width, parameters.device)
            amp, phase = response(parameters, gx, gy, width % 2 == 0, self.profile, self.ablation)
            filtered_ri = spec_ri * amp.unsqueeze(-1) if phase is None else self.mul(spec_ri, amp, phase)
            filtered = torch.fft.irfft2(torch.view_as_complex(filtered_ri), s=(height, width), dim=(-2, -1))
            if output_memory_format is torch.channels_last:
                return _ACTIVE_TO_DTYPE_CL_FN(filtered, out_dtype)
            if output_memory_format is not None:
                return filtered.to(dtype=out_dtype, memory_format=output_memory_format)
            return filtered if filtered.dtype == out_dtype else filtered.to(out_dtype)
