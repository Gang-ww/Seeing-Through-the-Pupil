import math
import torch
from torch import nn
from torch.nn import functional as F
from .tiny_a import LayerNorm2d, LayerScale, DropPath, Predictor, response, native_mul
from .pupil import ConvSwiGLU
from .ablations import VARIANTS

ARCHITECTURE_VERSION = 'Pupil-pan-1.0-swiglu-v7'


class StaticPredictor(nn.Module):
    def __init__(self, c, reduction):
        super().__init__()
        predictor = Predictor(c, 'full', reduction=reduction)
        self.raw = nn.Parameter(predictor.decoder.bias.detach().reshape(1, c, 12, 1, 1).clone())

    def forward(self, x):
        return self.raw.expand(x.shape[0], -1, -1, -1, -1)


class PupilBlock(nn.Module):
    def __init__(self, c, drop, variant, scale):
        super().__init__()
        self.variant = variant
        self.norm = LayerNorm2d(c)
        self.split = nn.Conv2d(c, 2*c, 1)
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c)
        pred_variant = variant if variant in ('no_p', 'no_q', 'std_bw', 'isotropic') else 'full'
        if variant == 'only_global':
            self.local = None
            self.global_branch = Predictor(c, 'full')
        elif variant == 'only_local':
            self.local = Predictor(c, 'full', reduction=4)
            self.global_branch = None
        else:
            self.local = StaticPredictor(c, 4) if variant == 'static_filter' else Predictor(c, pred_variant, reduction=4)
            self.global_branch = StaticPredictor(c, 8) if variant == 'static_filter' else Predictor(c, pred_variant)
        n_branches = (1 if self.local is not None else 0) + (1 if self.global_branch is not None else 0)
        self.out = nn.Conv2d(n_branches * c, c, 1)
        self.ls1, self.ls2 = LayerScale(c, scale), LayerScale(c, scale)
        self.drop = DropPath(drop)
        self.ffn = nn.Sequential(LayerNorm2d(c), ConvSwiGLU(c))

    def filter_values(self, value, predictor, grid):
        raw = predictor(value)
        with torch.autocast(value.device.type, enabled=False):
            h, w = value.shape[-2:]
            z = torch.fft.rfft2(value.float().contiguous())
            a, p = response(raw, *grid, w%2 == 0, 'pan', self.variant)
            filtered = z*a if p is None else torch.view_as_complex(native_mul(torch.view_as_real(z), a, p))
            return torch.fft.irfft2(filtered, s=(h,w)).to(value.dtype)

    def local_filter(self, x, grid):
        b,c,h,w = x.shape
        if h%4 or w%4:
            x = F.pad(x, (0, -w%4, 0, -h%4), mode='replicate')
        r,s = x.size(2)//4, x.size(3)//4
        tiles = x.reshape(b,c,r,4,s,4).permute(0,2,4,1,3,5).reshape(-1,c,4,4)
        y = self.filter_values(tiles, self.local, grid)
        return y.reshape(b,r,s,c,4,4).permute(0,3,1,4,2,5).reshape(b,c,r*4,s*4)[:,:,:h,:w]

    def forward(self, x, global_grid, local_grid):
        v,g = self.split(self.norm(x)).chunk(2,1)
        v,g = F.silu(self.dw(v)), F.silu(g)
        parts = []
        if self.local is not None:
            parts.append(self.local_filter(v, local_grid)*g)
        if self.global_branch is not None:
            parts.append(self.filter_values(v, self.global_branch, global_grid)*g)
        y = torch.cat(parts, 1) if len(parts)==2 else parts[0]
        x = x + self.drop(self.ls1(self.out(y)))
        return x + self.drop(self.ls2(self.ffn(x)))


class PupilPan(nn.Module):
    def __init__(
        self,
        in_channels_ms: int = 8,
        in_channels_pan: int = 1,
        channels: int = 48,
        num_groups: int = 7,
        drop_path_rate: float = 0.1,
        ffn_expansion: float = 8/3,
        variant: str = 'full',
        layer_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        if channels < 8 or channels % 8:
            raise ValueError('channels must be >= 8 and divisible by 8')
        if min(in_channels_ms, num_groups) < 1 or in_channels_pan != 1:
            raise ValueError('positive MS bands, depth; one PAN band required')
        if not 0 <= drop_path_rate < 1:
            raise ValueError('drop_path_rate must be in [0, 1)')
        if ffn_expansion != 8/3:
            raise ValueError("Pupil-pan uses SwiGLU expansion 8/3")
        if variant not in VARIANTS:
            raise ValueError(f'Unknown variant {variant!r}; choose from {VARIANTS}')
        if not math.isfinite(layer_scale_init) or layer_scale_init <= 0:
            raise ValueError('layer_scale_init must be finite and positive')
        self.config = dict(
            in_channels_ms=in_channels_ms,
            in_channels_pan=in_channels_pan,
            channels=channels,
            num_groups=num_groups,
            drop_path_rate=drop_path_rate,
            ffn_expansion=ffn_expansion,
            variant=variant,
            layer_scale_init=layer_scale_init,
        )
        self.input_conv = nn.Conv2d(in_channels_ms + in_channels_pan, channels, 3, padding=1)
        rates = torch.linspace(0, drop_path_rate, num_groups).tolist()
        self.blocks=nn.ModuleList(PupilBlock(channels,r,variant,layer_scale_init) for r in rates)
        self.output_conv = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels // 2, in_channels_ms, 3, padding=1),
        )
    def forward(self, lms: torch.Tensor, pan: torch.Tensor) -> torch.Tensor:
        if lms.ndim != 4 or pan.ndim != 4:
            raise ValueError('LMS and PAN must be BCHW tensors')
        if (
            lms.shape[1] != self.config['in_channels_ms']
            or pan.shape[1] != 1
            or lms.shape[0] != pan.shape[0]
            or lms.shape[-2:] != pan.shape[-2:]
        ):
            raise ValueError('LMS/PAN bands, batch or spatial dimensions do not match')
        x = self.input_conv(torch.cat([lms, pan], dim=1))
        def grid(h,w):
            return torch.fft.rfftfreq(w,device=x.device), torch.fft.fftfreq(h,device=x.device)[:,None]
        u = grid(*x.shape[-2:]) if self.config['variant'] != 'only_local' else None
        v = grid(4,4) if self.config['variant'] != 'only_global' else None
        for block in self.blocks:
            x = block(x,u,v)
        return self.output_conv(x) + lms


PupilLeFF = PupilPan
LEFF = ConvSwiGLU
LeFF = ConvSwiGLU
ButterAttention = PupilPan
ABFNet10_2 = PupilPan
ABFNet10_4 = PupilPan
FouriaBlock = PupilBlock
