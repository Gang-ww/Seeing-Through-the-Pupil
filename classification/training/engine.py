from __future__ import annotations

import contextlib
import math
import time

import torch
import torch.nn as nn

from data.mixing import mixup_or_cutmix

from .runtime import MetricTotals, topk_correct


def soft_target_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return nn.functional.cross_entropy(logits, targets)


def build_parameter_groups(model: nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (no_decay if param.ndim <= 1 or name.endswith("bias") else decay).append(param)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def build_scheduler(optimizer, steps_per_epoch: int, args, start_step: int = -1):
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    total_steps = max(args.epochs * steps_per_epoch, 1)
    min_ratio = args.min_lr / max(optimizer.param_groups[0]["lr"], 1e-12)

    def schedule(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max((step + 1) / warmup_steps, 1e-8)
        progress = min(max((step - warmup_steps) / max(total_steps - warmup_steps, 1), 0.0), 1.0)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule, last_epoch=start_step)


def rebuild_resume_scheduler(optimizer, steps_per_epoch, args, completed_epochs, learning_rate):

    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] = learning_rate
    return build_scheduler(optimizer, steps_per_epoch, args, start_step=completed_epochs * steps_per_epoch - 1)


def _move_images(images: torch.Tensor, device: torch.device, channels_last: bool) -> torch.Tensor:
    return images.to(device, memory_format=torch.channels_last, non_blocking=True) if channels_last else images.to(device, non_blocking=True)


def train_one_epoch(model, loader, optimizer, scheduler, epoch, args, context, ema=None):
    model.train()
    totals = MetricTotals(context.device)
    optimizer.zero_grad(set_to_none=True)
    started = window_start = time.perf_counter()
    window_steps = grad_norm_steps = 0
    clipped_steps = torch.zeros((), dtype=torch.int64, device=context.device)
    grad_norm_sum = torch.zeros((), dtype=torch.float64, device=context.device)
    grad_norm_max = torch.zeros((), dtype=torch.float64, device=context.device)
    is_cuda = context.device.type == "cuda"
    use_bf16, use_cl = is_cuda and not args.no_bf16, is_cuda and args.channels_last

    total_batches, accum = len(loader), args.accumulation_steps
    full_groups_end = total_batches - total_batches % accum


    for step, (images, targets) in enumerate(loader):
        images = _move_images(images, context.device, use_cl)
        targets = targets.to(context.device, non_blocking=True)
        mixed_images, soft_targets = mixup_or_cutmix(
            images, targets, classes=args.num_classes, mixup_alpha=args.mixup, cutmix_alpha=args.cutmix,
            probability=args.mix_probability, smoothing=args.label_smoothing, group_size=args.mix_group_size,
        )
        del images
        group_size = accum if step < full_groups_end else total_batches - full_groups_end
        update = (step + 1) % accum == 0 or step + 1 == total_batches
        sync_ctx = model.no_sync() if context.distributed and not update else contextlib.nullcontext()
        with sync_ctx:
            with torch.autocast(device_type=context.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(mixed_images)
                loss = soft_target_cross_entropy(logits, soft_targets)
            if args.check_finite_every_step or (step + 1) % args.print_freq == 0 or step + 1 == total_batches:
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch={epoch} step={step}: {loss.item()}")
            (loss / group_size if group_size > 1 else loss).backward()
        del mixed_images, soft_targets

        if update:
            if args.clip_grad > 0:
                gnorm = nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad, error_if_nonfinite=True).detach().to(torch.float64)
                clipped_steps.add_(gnorm > args.clip_grad)
                grad_norm_sum.add_(gnorm)
                grad_norm_max = torch.maximum(grad_norm_max, gnorm)
                grad_norm_steps += 1
            optimizer.step()
            if ema is not None:
                ema.update()

            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        top1, top5 = topk_correct(logits.detach(), targets)
        totals.update(loss, top1, top5, targets.shape[0])
        window_steps += 1
        if context.is_main and ((step + 1) % args.print_freq == 0 or (epoch == 0 and step in (1,19,39))):
            now = time.perf_counter()
            img_s = (window_steps * args.batch_size) / max(now - window_start, 1e-6)
            print(f"  ep {epoch:03d} [{step + 1:04d}/{total_batches:04d}] loss {loss.item():.4f} | lr {optimizer.param_groups[0]['lr']:.2e} | {img_s:.1f} img/s", flush=True)
            window_start, window_steps = now, 0

    metrics = totals.synchronize(context.distributed)
    metrics["mixed_input_hard_top1"] = metrics.pop("top1")
    metrics["mixed_input_hard_top5"] = metrics.pop("top5")
    elapsed = time.perf_counter() - started
    metrics["seconds"] = elapsed
    metrics["throughput_img_s_gpu"] = (metrics["samples"] / max(elapsed, 1e-6)) / max(context.world_size, 1)
    if grad_norm_steps > 0:
        metrics["grad_norm_mean"] = (grad_norm_sum / grad_norm_steps).item()
        metrics["grad_norm_max"] = grad_norm_max.item()
        metrics["grad_clip_fraction"] = clipped_steps.item() / grad_norm_steps
    return metrics


@torch.inference_mode()
def validate(model, loader, args, context):
    model.eval()
    totals = MetricTotals(context.device)
    is_cuda = context.device.type == "cuda"
    use_bf16, use_cl = is_cuda and not args.no_bf16, is_cuda and args.channels_last
    for images, targets in loader:
        images = _move_images(images, context.device, use_cl)
        targets = targets.to(context.device, non_blocking=True)
        with torch.autocast(device_type=context.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, targets)
        top1, top5 = topk_correct(logits, targets)
        totals.update(loss, top1, top5, targets.shape[0])
    return totals.synchronize(context.distributed)
