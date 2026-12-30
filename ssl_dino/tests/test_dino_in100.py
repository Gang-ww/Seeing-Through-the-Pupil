from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dino_loss import DINOLoss
from ssl_models import DINOHead, MultiCropWrapper, build_backbone


@pytest.mark.parametrize(
    "name,expected_dim,supports_96",
    [
        ("pupil_n", 384, True),
        ("pupil_n_fixed", 384, True),
        ("resnet18", 512, True),
        ("convnext_nano", 640, True),
        ("swin_n", 512, True),
        ("gfnet_h_ti", 512, False),
        ("dfformer_n", 384, False),
    ],
)
def test_backbones_forward_backward_2view_and_multicrop(name: str, expected_dim: int, supports_96: bool):
    bb, dim = build_backbone(name, drop_path_rate=0.1)
    assert dim == expected_dim

    student = MultiCropWrapper(bb, DINOHead(dim, out_dim=256, hidden_dim=128, bottleneck_dim=32))
    t_bb, _ = build_backbone(name, drop_path_rate=0.0)
    teacher = MultiCropWrapper(t_bb, DINOHead(dim, out_dim=256, hidden_dim=128, bottleneck_dim=32))
    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad = False

    g1, g2 = torch.randn(2, 3, 224, 224), torch.randn(2, 3, 224, 224)
    view_sets = [[g1, g2]]
    if supports_96:
        l1, l2 = torch.randn(2, 3, 96, 96), torch.randn(2, 3, 96, 96)
        view_sets.append([g1, g2, l1, l2])

    for views in view_sets:
        loss_fn = DINOLoss(out_dim=256, ncrops=len(views), nepochs=10, warmup_teacher_temp_epochs=2)
        with torch.no_grad():
            t_out, t_feats = teacher(views[:2], return_feats=True)
        s_out, s_feats = student(views, return_feats=True)
        assert t_feats.shape == (4, expected_dim)
        assert s_feats.shape == (2 * len(views), expected_dim)

        loss = loss_fn(s_out, t_out, epoch=0)
        assert torch.isfinite(loss)
        student.zero_grad(set_to_none=True)
        loss.backward()
        grad_ok = any(p.grad is not None and torch.isfinite(p.grad).all() for p in student.parameters())
        assert grad_ok


def test_pupil_n_parameter_count_matches_paper():
    bb, dim = build_backbone("pupil_n", drop_path_rate=0.0)
    assert dim == 384
    params_m = sum(p.numel() for p in bb.parameters()) / 1e6
    assert 12.20 <= params_m <= 12.35, f"Expected ~12.28M backbone params (12.67M w/ 1k head), got {params_m:.3f}M"


def test_class_list_has_100_unique_synsets():
    classes = [
        line.strip()
        for line in (ROOT / "data" / "imagenet100_classes.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(classes) == 100
    assert len(set(classes)) == 100
    assert all(c.startswith("n") and len(c) == 9 for c in classes)


def test_launcher_lf_line_endings():
    raw = (ROOT / "run_dino.sh").read_bytes()
    assert b"\r" not in raw
