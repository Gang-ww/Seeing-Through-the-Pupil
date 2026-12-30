from typing import Dict, Tuple
from torch import nn
from mmengine.optim import DefaultOptimWrapperConstructor
from mmengine.registry import MODELS, OPTIM_WRAPPER_CONSTRUCTORS
from .backbone import PupilTiny


def get_pupil_layer_id(param_name: str, stage2_depth: int = 9) -> Tuple[int, int]:

    num_s2_groups = max(1, (stage2_depth + 2) // 3)
    stage3_layer = 3 + num_s2_groups
    max_layer = stage3_layer + 1
    name = param_name[7:] if param_name.startswith("module.") else param_name
    if not name.startswith("backbone."):
        return max_layer, max_layer
    sub = name[len("backbone."):]
    if sub.startswith(("stem.", "downsamples.0.")):
        return 0, max_layer
    if sub.startswith("stages.0."):
        return 1, max_layer
    if sub.startswith(("downsamples.1.", "stages.1.")):
        return 2, max_layer
    if sub.startswith("downsamples.2."):
        return 3, max_layer
    if sub.startswith("stages.2.blocks."):
        parts = sub.split(".")
        block_idx = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0
        group_size = max(1, (stage2_depth + num_s2_groups - 1) // num_s2_groups)
        return 3 + min(block_idx // group_size, num_s2_groups - 1), max_layer
    if sub.startswith(("downsamples.3.", "stages.3.")):
        return stage3_layer, max_layer

    return max_layer, max_layer


def build_pupil_layer_decay_param_groups(
    model: nn.Module,
    *,
    base_lr: float,
    base_wd: float,
    decay_rate: float = 0.9,
) -> list[Dict[str, object]]:

    backbone = getattr(model, "backbone", model)
    stage2_depth = len(backbone.stages[2].blocks) if hasattr(backbone, "stages") and len(backbone.stages) > 2 else 9
    grouped: Dict[Tuple[int, bool], Dict[str, object]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        layer_id, max_layer = get_pupil_layer_id(name, stage2_depth=stage2_depth)
        no_decay = param.ndim <= 1 or name.endswith(".bias")
        key = (layer_id, no_decay)
        if key not in grouped:
            scale = decay_rate ** (max_layer - layer_id)
            grouped[key] = {
                "params": [],
                "lr": base_lr * scale,
                "lr_scale": scale,
                "weight_decay": 0.0 if no_decay else base_wd,
                "layer_id": layer_id,
            }
        grouped[key]["params"].append(param)
    return [grouped[k] for k in sorted(grouped)]


class PupilLayerDecayOptimWrapperConstructor(DefaultOptimWrapperConstructor):


    def add_params(self, params, module, **kwargs) -> None:
        decay_rate = float(self.paramwise_cfg.get("decay_rate", 0.9))
        groups = build_pupil_layer_decay_param_groups(
            module,
            base_lr=float(self.base_lr),
            base_wd=float(self.base_wd or 0.0),
            decay_rate=decay_rate,
        )
        params.extend(groups)


if "PupilTiny" not in MODELS.module_dict:
    MODELS.register_module(module=PupilTiny)
if "PupilLayerDecayOptimWrapperConstructor" not in OPTIM_WRAPPER_CONSTRUCTORS.module_dict:
    OPTIM_WRAPPER_CONSTRUCTORS.register_module(
        name="PupilLayerDecayOptimWrapperConstructor",
        module=PupilLayerDecayOptimWrapperConstructor,
    )
