import math
from dataclasses import dataclass
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

DEFAULT_DROP_PATH = 0.2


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


class Predictor(nn.Module):
    def __init__(self, c, variant, reduction=8):
        super().__init__()
        self.proj = nn.Conv2d(c, c//reduction, 1)
        self.pool_norm = nn.LayerNorm(c//reduction, eps=1e-6)
        self.expand = nn.Linear(c//reduction, c)
        self.decoder = GroupedLinear(c//8, 8, 96)

        with torch.no_grad():
            b = self.decoder.bias.view(c,12)
            w = self.decoder.weight.view(c,12,8)
            b[:,0:2] = torch.logit((torch.tensor([.20,.24])-.005)/.645)
            b[:,3] = math.log(.5/6)
            b[:,5] = math.log(1/3)
            gains = torch.tensor([[1.,.8,.4],[.4,.8,1.],[.4,1.2,.4],[1.,.6,1.]])
            b[:,6:9] = torch.logit(gains[torch.arange(c)%4]/2)
            angles = torch.arange(c)*math.pi/c
            b[:,9], b[:,10] = angles.cos(), angles.sin()
            w[:,[3,5,11]] = 0
            kept_map = {
                'full': tuple(range(12)),
                'no_upm': tuple(range(9)),
                'standard_butterworth': (0, 1, 2, 4, 6, 7, 8, 9, 10, 11),
                'std_bw': (0, 1, 2, 4, 6, 7, 8, 9, 10, 11),
                'no_p': (0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11),
                'no_q': (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11),
                'isotropic': (0, 4, 5, 6, 7, 8, 9, 10, 11),
            }
            self.kept = kept_map[variant]
            if variant != 'full':
                k = list(self.kept)
                self.decoder.bias = nn.Parameter(b[:, k].reshape(c // 8, -1))
                self.decoder.weight = nn.Parameter(w[:, k].reshape(c // 8, -1, 8))
                self.decoder.out_features = 8 * len(k)

    def forward(self, v):
        z = self.proj(v)
        with torch.autocast(v.device.type, enabled=False):
            z = F.silu(z.float()).mean((-1, -2))
            h = F.silu(self.expand(self.pool_norm(z))).reshape(len(v), -1, 8)
            out = self.decoder(h).reshape(len(v), v.shape[1], len(self.kept), 1, 1)
            if len(self.kept) == 12:
                return out
            if self.kept == tuple(range(9)):
                return F.pad(out, (0, 0, 0, 0, 0, 3))
            cols = [None] * 12
            for pos, idx in enumerate(self.kept):
                cols[idx] = out[:, :, pos:pos + 1]
            defaults = {
                1: cols[0],
                2: torch.zeros_like(out[:, :, :1]),
                3: torch.full_like(out[:, :, :1], math.log(0.5 / 6.0)),
                5: torch.full_like(out[:, :, :1], math.log(1.0 / 3.0)),
            }
            for idx in range(12):
                if cols[idx] is None:
                    cols[idx] = defaults.get(idx, torch.zeros_like(out[:, :, :1]))
            return torch.cat(cols, dim=2)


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

def decode(raw,profile):
    du,dv,angle,p,n,q,gl,gm,gh,bu,bv,alpha=raw.unbind(2)
    return (bounded(du,0,profile),bounded(dv,0,profile),angle,bounded(p,1,profile),
            bounded(n,2,profile),bounded(q,3,profile),bounded(gl,4,profile),
            bounded(gm,4,profile),bounded(gh,4,profile),bu,bv,alpha)

def response(raw,u,v,even,profile="classification",variant="full"):
    du,dv,angle,shape,n,tail,gl,gm,gh,bu,bv,alpha=decode(raw,profile)
    if variant in ("standard_butterworth", "std_bw"):
        shape,tail=2.,1.
    elif variant=="no_p":
        shape=2.
    elif variant=="no_q":
        tail=1.
    elif variant=="isotropic":
        dv,shape=du,2.
    if variant=="isotropic":
        x = u/du
        y = v/du
    else:
        co,si = angle.cos(),angle.sin()
        x = (co*u+si*v)/du
        y = (co*v-si*u)/dv

    lx = shape*x.abs().clamp_min(1e-12).log()
    ly = shape*y.abs().clamp_min(1e-12).log()
    logr = torch.logaddexp(lx,ly)/shape
    if variant in ("standard_butterworth", "std_bw", "no_q"):
        low=torch.sigmoid(-2*n*logr)
    else:
        t = torch.expm1(math.log(2)/tail).log()+(2*n)*logr
        low = torch.exp(-tail*F.softplus(t))
    high = 1-low
    amp = gl*low.square()+2*gm*low*high+gh*high.square()
    if variant=="phase_only": amp = torch.ones_like(amp)
    if variant=="amplitude_only": return _pair_real_fft_boundary(amp,even,1.),None
    if variant=="no_upm": return _pair_real_fft_boundary(amp,even,1.),None
    phi = -2*alpha*torch.atan(bu*x+bv*y)
    return _pair_real_fft_boundary(amp,even,1.), _pair_real_fft_boundary(phi,even,-1.)


def native_mul(z,a,p):
    x,y = z.unbind(-1)
    c,s = a*p.cos(),a*p.sin()
    return torch.stack((x*c-y*s,x*s+y*c),-1)
