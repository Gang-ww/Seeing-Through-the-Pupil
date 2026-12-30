from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import ImageFolder

from augmentations import DINOAugmentation, build_eval_transform
from dino_loss import DINOLoss
from ssl_models import DINOHead, MultiCropWrapper, build_backbone, list_backbones


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main() -> bool:
    return get_rank() == 0


def init_distributed() -> tuple[torch.device, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://", world_size=world_size, rank=rank)
        dist.barrier()
        return torch.device(f"cuda:{local_rank}"), local_rank
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device, 0


def cosine_scheduler(
    base_value: float, final_value: float, epochs: int, niter_per_ep: int, warmup_epochs: int = 0, start_warmup_value: float = 0.0
) -> np.ndarray:
    warmup_iters = warmup_epochs * niter_per_ep
    warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters) if warmup_iters > 0 else np.array([])
    iters = np.arange(max(epochs * niter_per_ep - warmup_iters, 0))
    schedule = final_value + 0.5 * (base_value - final_value) * (1.0 + np.cos(np.pi * iters / max(len(iters), 1)))
    schedule = np.concatenate((warmup_schedule, schedule))
    assert len(schedule) == epochs * niter_per_ep
    return schedule


def get_params_groups(model: nn.Module) -> list[dict]:
    regularized, not_regularized = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith(".bias") or param.ndim == 1 or "norm" in name or "scale" in name:
            not_regularized.append(param)
        else:
            regularized.append(param)
    return [
        {"params": regularized},
        {"params": not_regularized, "weight_decay": 0.0},
    ]


def cancel_gradients_last_layer(epoch: int, model: nn.Module, freeze_last_layer: int) -> None:
    if epoch >= freeze_last_layer:
        return
    for name, param in model.named_parameters():
        if "last_layer" in name:
            param.grad = None


@torch.no_grad()
def update_teacher_ema(student: nn.Module, teacher: nn.Module, momentum: float) -> None:
    s_mod = student.module if isinstance(student, DDP) else student
    s_params = [p.detach() for p in s_mod.parameters()]
    t_params = list(teacher.parameters())
    torch._foreach_mul_(t_params, momentum)
    torch._foreach_add_(t_params, s_params, alpha=1.0 - momentum)


def _clean_state_dict(mod: nn.Module) -> dict:
    raw = mod.module if isinstance(mod, DDP) else mod
    return {k.replace("._orig_mod.", ".").replace("_orig_mod.", ""): v for k, v in raw.state_dict().items()}


@torch.no_grad()
def evaluate_online_probe(
    backbone: nn.Module,
    linear_probe: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    channels_last: bool = False,
) -> tuple[float, float]:
    backbone.eval()
    linear_probe.eval()
    correct1 = torch.zeros((), device=device, dtype=torch.float64)
    correct5 = torch.zeros((), device=device, dtype=torch.float64)
    total = torch.zeros((), device=device, dtype=torch.float64)

    for images, targets in val_loader:
        images = images.to(device, non_blocking=True)
        if channels_last:
            images = images.to(memory_format=torch.channels_last)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            feats = backbone(images)
            logits = linear_probe(feats.float())
        _, pred = logits.topk(5, dim=1, largest=True, sorted=True)
        correct = pred.eq(targets.view(-1, 1).expand_as(pred))
        correct1 += correct[:, :1].sum()
        correct5 += correct[:, :5].sum()
        total += targets.numel()

    if is_dist():
        dist.all_reduce(correct1, op=dist.ReduceOp.SUM)
        dist.all_reduce(correct5, op=dist.ReduceOp.SUM)
        dist.all_reduce(total, op=dist.ReduceOp.SUM)

    n = max(float(total.item()), 1.0)
    return 100.0 * float(correct1.item()) / n, 100.0 * float(correct5.item()) / n


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ImageNet-100 DINO SSL pre-training (two-view or multi-crop).")
    parser.add_argument("--data-dir", type=Path, required=True, help="ImageNet-100 root with train/ and val/ folders.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for logs and checkpoints.")
    parser.add_argument("--backbone", type=str, default="pupil_n", choices=list_backbones())
    parser.add_argument("--protocol", type=str, default="solo_2view", choices=("solo_2view", "multicrop"))
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size-per-gpu", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4, help="Base LR at batch size 256 (linearly scaled).")
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=0.04)
    parser.add_argument("--weight-decay-end", type=float, default=0.4)
    parser.add_argument("--drop-path", type=float, default=0.1)
    parser.add_argument("--out-dim", type=int, default=65536)
    parser.add_argument("--use-bn-in-head", action="store_true")
    parser.add_argument("--norm-last-layer", action="store_true", default=True)
    parser.add_argument("--momentum-teacher", type=float, default=0.996)
    parser.add_argument("--warmup-teacher-temp", type=float, default=0.04)
    parser.add_argument("--teacher-temp", type=float, default=0.07)
    parser.add_argument("--warmup-teacher-temp-epochs", type=int, default=30)
    parser.add_argument("--freeze-last-layer", type=int, default=1)
    parser.add_argument("--clip-grad", type=float, default=3.0)
    parser.add_argument("--precision", type=str, default="bf16", choices=("fp32", "bf16"))
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--last-interval", type=int, default=5)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-interval", type=int, default=5)
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device, local_rank = init_distributed()
    world_size = get_world_size()

    torch.manual_seed(args.seed + get_rank())
    np.random.seed(args.seed + get_rank())
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if is_main():
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "config.json").write_text(
            json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2),
            encoding="utf-8",
        )

    if args.protocol == "solo_2view":
        local_crops = 0
        global_scale = (0.08, 1.0)
        local_scale = (0.05, 0.25)
    else:
        local_crops = 6
        global_scale = (0.4, 1.0)
        local_scale = (0.05, 0.4)
    ncrops = 2 + local_crops

    train_transform = DINOAugmentation(
        global_crop_size=224,
        local_crop_size=96,
        global_crops_scale=global_scale,
        local_crops_scale=local_scale,
        local_crops_number=local_crops,
    )
    train_dataset = ImageFolder(args.data_dir / "train", transform=train_transform)
    val_dataset = ImageFolder(args.data_dir / "val", transform=build_eval_transform(224))
    num_classes = len(train_dataset.classes)
    if num_classes != 100 or train_dataset.class_to_idx != val_dataset.class_to_idx:
        raise ValueError("ImageNet-100 train/val must contain the same 100 synsets with identical label indices")

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if is_dist() else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if is_dist() else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size_per_gpu,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=args.prefetch_factor if args.workers > 0 else None,
    )
    val_workers = min(args.workers, 6)
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size_per_gpu * 2,
        shuffle=False,
        sampler=val_sampler,
        num_workers=val_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=val_workers > 0,
    )

    student_bb, embed_dim = build_backbone(args.backbone, drop_path_rate=args.drop_path)
    teacher_bb, _ = build_backbone(args.backbone, drop_path_rate=0.0)
    bb_params_m = sum(p.numel() for p in student_bb.parameters()) / 1e6

    student = MultiCropWrapper(
        student_bb,
        DINOHead(embed_dim, args.out_dim, use_bn=args.use_bn_in_head, norm_last_layer=args.norm_last_layer),
    ).to(device)
    teacher = MultiCropWrapper(
        teacher_bb,
        DINOHead(embed_dim, args.out_dim, use_bn=args.use_bn_in_head, norm_last_layer=True),
    ).to(device)
    if args.channels_last:
        student.backbone.to(memory_format=torch.channels_last)
        teacher.backbone.to(memory_format=torch.channels_last)
    if is_dist() and any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in student.modules()):
        student = nn.SyncBatchNorm.convert_sync_batchnorm(student)
        teacher = nn.SyncBatchNorm.convert_sync_batchnorm(teacher)

    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad = False


    online_probe_student = nn.Linear(embed_dim, num_classes).to(device)
    online_probe_teacher = nn.Linear(embed_dim, num_classes).to(device)
    if is_dist():
        online_probe_student = DDP(online_probe_student, device_ids=[local_rank], output_device=local_rank)
        online_probe_teacher = DDP(online_probe_teacher, device_ids=[local_rank], output_device=local_rank)

    dino_loss_fn = DINOLoss(
        out_dim=args.out_dim,
        ncrops=ncrops,
        warmup_teacher_temp=args.warmup_teacher_temp,
        teacher_temp=args.teacher_temp,
        warmup_teacher_temp_epochs=args.warmup_teacher_temp_epochs,
        nepochs=args.epochs,
    ).to(device)

    total_bs = args.batch_size_per_gpu * world_size
    scaled_lr = args.lr * total_bs / 256.0
    optimizer = torch.optim.AdamW(get_params_groups(student), lr=scaled_lr, fused=(device.type == "cuda"))
    probe_opt_s = torch.optim.SGD(online_probe_student.parameters(), lr=0.1 * total_bs / 256.0, momentum=0.9, weight_decay=0.0, fused=(device.type == "cuda"))
    probe_opt_t = torch.optim.SGD(online_probe_teacher.parameters(), lr=0.1 * total_bs / 256.0, momentum=0.9, weight_decay=0.0, fused=(device.type == "cuda"))

    niter_per_ep = len(train_loader)
    lr_schedule = cosine_scheduler(scaled_lr, args.min_lr, args.epochs, niter_per_ep, warmup_epochs=args.warmup_epochs)
    wd_schedule = cosine_scheduler(args.weight_decay, args.weight_decay_end, args.epochs, niter_per_ep)
    momentum_schedule = cosine_scheduler(args.momentum_teacher, 1.0, args.epochs, niter_per_ep)
    probe_lr_schedule = cosine_scheduler(0.1 * total_bs / 256.0, 0.0, args.epochs, niter_per_ep)

    amp_dtype = torch.bfloat16 if (args.precision == "bf16" and device.type == "cuda") else None
    start_epoch = 0
    best_top1 = 0.0

    if args.resume and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        student.load_state_dict(ckpt["student"])
        teacher.load_state_dict(ckpt["teacher"])
        dino_loss_fn.load_state_dict(ckpt["dino_loss"])
        optimizer.load_state_dict(ckpt["optimizer"])
        (online_probe_student.module if isinstance(online_probe_student, DDP) else online_probe_student).load_state_dict(ckpt["probe_s"])
        (online_probe_teacher.module if isinstance(online_probe_teacher, DDP) else online_probe_teacher).load_state_dict(ckpt["probe_t"])
        if "probe_opt_s" in ckpt and "probe_opt_t" in ckpt:
            probe_opt_s.load_state_dict(ckpt["probe_opt_s"])
            probe_opt_t.load_state_dict(ckpt["probe_opt_t"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_top1 = float(ckpt.get("best_top1", 0.0))

    student_raw, teacher_raw = student, teacher
    if is_dist():
        student = DDP(
            student_raw, device_ids=[local_rank], output_device=local_rank,
            broadcast_buffers=False, gradient_as_bucket_view=True,
        )
    fwd_student, fwd_teacher = student, teacher_raw
    compiled = False
    if args.compile and device.type == "cuda":
        from torch import _dynamo as dynamo_mod
        dynamo_mod.config.cache_size_limit = max(128, dynamo_mod.config.cache_size_limit)
        if args.backbone.startswith("pupil"):
            from models.spectral import SpectralExpertFilter
            for side in (56, 28, 14, 7):
                try:
                    SpectralExpertFilter._frequency_grid(side, side, device)
                except Exception:
                    pass
        fwd_student = torch.compile(student, mode="default", dynamic=False)
        fwd_teacher = torch.compile(teacher_raw, mode="default", dynamic=False)
        compiled = True

    if is_main():
        print(
            f"[DINO-IN100] backbone={args.backbone} ({bb_params_m:.2f}M, dim={embed_dim}) "
            f"protocol={args.protocol} (ncrops={ncrops}) total_bs={total_bs} scaled_lr={scaled_lr:.6f} "
            f"epochs={args.epochs} train={len(train_dataset)} val={len(val_dataset)} classes={num_classes}"
        )

    metrics_path = args.out_dir / "metrics.jsonl"

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        student.train()


        teacher.train()
        online_probe_student.train()
        online_probe_teacher.train()

        loss_sum = torch.zeros((), device=device)
        for step, (views, targets) in enumerate(train_loader):
            it = epoch * niter_per_ep + step
            for i, pg in enumerate(optimizer.param_groups):
                pg["lr"] = float(lr_schedule[it])
                if i == 0:
                    pg["weight_decay"] = float(wd_schedule[it])
            for pg in probe_opt_s.param_groups:
                pg["lr"] = float(probe_lr_schedule[it])
            for pg in probe_opt_t.param_groups:
                pg["lr"] = float(probe_lr_schedule[it])

            if ncrops == 2:
                x_all = torch.cat(views, dim=0)
                if args.channels_last:
                    x_all = x_all.to(device, non_blocking=True, memory_format=torch.channels_last)
                else:
                    x_all = x_all.to(device, non_blocking=True)
                s_in = t_in = x_all
            else:
                views = [
                    v.to(device, non_blocking=True, memory_format=torch.channels_last)
                    if args.channels_last else v.to(device, non_blocking=True)
                    for v in views
                ]
                s_in, t_in = views, views[:2]
            targets = targets.to(device, non_blocking=True)
            bsz = targets.shape[0]

            def _fwd():
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    with torch.no_grad():
                        t_out, t_feats = fwd_teacher(t_in, return_feats=True)
                    s_out, s_feats = fwd_student(s_in, return_feats=True)
                    return t_out, t_feats, s_out, s_feats, dino_loss_fn(s_out, t_out, epoch)

            if compiled and it == start_epoch * niter_per_ep:
                try:
                    teacher_out, teacher_feats, student_out, student_feats, loss = _fwd()
                except Exception as exc:
                    if is_main():
                        print(f"[compile] failed, falling back to eager: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                    fwd_student, fwd_teacher, compiled = student, teacher_raw, False
                    dynamo_mod.reset()
                    teacher_out, teacher_feats, student_out, student_feats, loss = _fwd()
            else:
                teacher_out, teacher_feats, student_out, student_feats, loss = _fwd()

            if step % 100 == 0 and not math.isfinite(float(loss.item())):
                raise RuntimeError(f"Non-finite DINO loss at epoch {epoch} step {step}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.clip_grad)
            cancel_gradients_last_layer(epoch, student, args.freeze_last_layer)
            optimizer.step()

            update_teacher_ema(student_raw, teacher_raw, float(momentum_schedule[it]))


            global_targets = targets.repeat(2)
            s_global_feats = student_feats[: 2 * bsz].detach().float()
            t_global_feats = teacher_feats.detach().float()

            probe_opt_s.zero_grad(set_to_none=True)
            F.cross_entropy(online_probe_student(s_global_feats), global_targets).backward()
            probe_opt_s.step()

            probe_opt_t.zero_grad(set_to_none=True)
            F.cross_entropy(online_probe_teacher(t_global_feats), global_targets).backward()
            probe_opt_t.step()

            loss_sum += loss.detach()

        avg_loss = float(loss_sum.item()) / max(niter_per_ep, 1)
        do_eval = ((epoch + 1) % args.eval_interval == 0) or (epoch + 1 == args.epochs)
        s_t1 = s_t5 = t_t1 = t_t5 = float("nan")
        if do_eval:
            s_bb = (student.module if isinstance(student, DDP) else student).backbone
            s_t1, s_t5 = evaluate_online_probe(s_bb, online_probe_student, val_loader, device, amp_dtype, args.channels_last)
            t_t1, t_t5 = evaluate_online_probe(teacher_raw.backbone, online_probe_teacher, val_loader, device, amp_dtype, args.channels_last)

        if is_main():
            elapsed = time.time() - t0
            record = {
                "epoch": epoch + 1,
                "loss": round(avg_loss, 5),
                "lr": float(lr_schedule[epoch * niter_per_ep]),
                "student_top1": None if math.isnan(s_t1) else round(s_t1, 3),
                "student_top5": None if math.isnan(s_t5) else round(s_t5, 3),
                "teacher_top1": None if math.isnan(t_t1) else round(t_t1, 3),
                "teacher_top5": None if math.isnan(t_t5) else round(t_t5, 3),
                "sec": round(elapsed, 1),
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            if do_eval:
                print(
                    f"Epoch {epoch+1:03d}/{args.epochs} | loss={avg_loss:.4f} | "
                    f"student Top1/5={s_t1:.2f}/{s_t5:.2f} | teacher Top1/5={t_t1:.2f}/{t_t5:.2f} | {elapsed:.1f}s",
                    flush=True,
                )
            else:
                print(f"Epoch {epoch+1:03d}/{args.epochs} | loss={avg_loss:.4f} | {elapsed:.1f}s", flush=True)

            ckpt = {
                "epoch": epoch,
                "backbone": args.backbone,
                "protocol": args.protocol,
                "student": _clean_state_dict(student_raw),
                "teacher": _clean_state_dict(teacher_raw),
                "dino_loss": dino_loss_fn.state_dict(),
                "optimizer": optimizer.state_dict(),
                "probe_s": (online_probe_student.module if isinstance(online_probe_student, DDP) else online_probe_student).state_dict(),
                "probe_t": (online_probe_teacher.module if isinstance(online_probe_teacher, DDP) else online_probe_teacher).state_dict(),
                "probe_opt_s": probe_opt_s.state_dict(),
                "probe_opt_t": probe_opt_t.state_dict(),
                "best_top1": best_top1,
            }
            if (epoch + 1) % args.last_interval == 0 or epoch + 1 == args.epochs:
                torch.save(ckpt, args.out_dir / "last.pth")
            if do_eval and max(s_t1, t_t1) > best_top1:
                best_top1 = max(s_t1, t_t1)
                ckpt["best_top1"] = best_top1
                torch.save(ckpt, args.out_dir / "best.pth")
            if (epoch + 1) % args.save_interval == 0:
                torch.save(ckpt, args.out_dir / f"epoch_{epoch+1:03d}.pth")

    if is_dist():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
