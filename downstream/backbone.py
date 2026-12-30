from pathlib import Path
import sys
import torch
from torch import nn

_CLS_ROOT = Path(__file__).resolve().parents[1] / "classification"
if str(_CLS_ROOT) not in sys.path:
    sys.path.insert(0, str(_CLS_ROOT))

from models.butterflow import build_butterflow_pyramid, SWIGLU_DEFAULT_EXPANSION, SpectralExpertFilter

DEFAULT = Path(__file__).resolve().parents[1] / "weights" / "classification" / "pupil_t_in1k.pth"


class PupilTiny(nn.Module):
    def __init__(self, pretrained=str(DEFAULT), drop_path=0.2, checkpointing=True, load_last_norm=True):
        super().__init__()
        cfg, self.stem, self.downsamples, self.stages = build_butterflow_pyramid(
            "tiny", drop_path, 0.0, SWIGLU_DEFAULT_EXPANSION,
            allow_window_pad=True, gradient_checkpointing=checkpointing,
        )
        for module in self.modules():
            if isinstance(module, SpectralExpertFilter):
                module.profile = "classification"
        if pretrained is not None:
            ck = torch.load(pretrained, map_location="cpu", weights_only=False)
            state = ck.get("ema_model", ck.get("model", ck))
            self.load_state_dict(
                {k: v for k, v in state.items() if not k.startswith(("norm.", "head."))},
                strict=True,
            )
        else:
            state = None
        self.output_norms = nn.ModuleList(nn.LayerNorm(c, eps=1e-6) for c in cfg.channels)
        if load_last_norm and state is not None and "norm.weight" in state:
            self.output_norms[-1].load_state_dict({k: state["norm." + k] for k in ("weight", "bias")})

    def forward(self, x):
        x = self.stem(x)
        outputs = []
        for down, stage, norm in zip(self.downsamples, self.stages, self.output_norms):
            x = stage(down(x))
            outputs.append(norm(x.movedim(1, -1)).movedim(-1, 1).contiguous())
        return tuple(outputs)
