from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F


def _soft_labels(targets: torch.Tensor, classes: int, smoothing: float) -> torch.Tensor:
    labels = F.one_hot(targets, num_classes=classes).float()
    return labels * (1.0 - smoothing) + smoothing / classes


def _mix_group(
    images: torch.Tensor,
    labels: torch.Tensor,
    mixup_alpha: float,
    cutmix_alpha: float,
    probability: float,
) -> Tuple[torch.Tensor, torch.Tensor]:

    if (
        probability <= 0.0
        or (mixup_alpha <= 0.0 and cutmix_alpha <= 0.0)
        or torch.rand((), device="cpu") >= probability
    ):
        return images, labels
    permutation = torch.randperm(images.shape[0], device=images.device)
    use_cutmix = cutmix_alpha > 0.0 and (
        mixup_alpha <= 0.0 or bool(torch.rand((), device="cpu") < 0.5)
    )
    alpha = cutmix_alpha if use_cutmix else mixup_alpha
    beta = torch.distributions.Beta(alpha, alpha)
    lam = float(beta.sample().item())
    if use_cutmix:
        height, width = images.shape[-2:]
        ratio = math.sqrt(1.0 - lam)
        cut_h, cut_w = int(height * ratio), int(width * ratio)
        center_y = int(torch.randint(height, (), device="cpu").item())
        center_x = int(torch.randint(width, (), device="cpu").item())
        y1, y2 = max(center_y - cut_h // 2, 0), min(center_y + cut_h // 2, height)
        x1, x2 = max(center_x - cut_w // 2, 0), min(center_x + cut_w // 2, width)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[permutation, :, y1:y2, x1:x2]
        lam = 1.0 - ((y2 - y1) * (x2 - x1) / (height * width))
    else:
        mixed = torch.lerp(images[permutation], images, lam)
    return mixed, torch.lerp(labels[permutation], labels, lam)


def mixup_or_cutmix(
    images: torch.Tensor,
    targets: torch.Tensor,
    classes: int,
    mixup_alpha: float,
    cutmix_alpha: float,
    probability: float,
    smoothing: float,
    group_size: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    labels = _soft_labels(targets, classes, smoothing)
    batch = images.shape[0]
    if group_size <= 0 or group_size >= batch:
        return _mix_group(images, labels, mixup_alpha, cutmix_alpha, probability)


    out_images = torch.empty_like(images)
    out_labels = torch.empty_like(labels)
    for start in range(0, batch, group_size):
        end = min(start + group_size, batch)
        mixed_img, mixed_lbl = _mix_group(
            images[start:end], labels[start:end], mixup_alpha, cutmix_alpha, probability
        )
        out_images[start:end].copy_(mixed_img)
        out_labels[start:end].copy_(mixed_lbl)
    return out_images, out_labels
