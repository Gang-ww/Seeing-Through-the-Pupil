from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
import random
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.distributed as dist

from models import MODEL_CONFIGS, ABLATIONS


MODEL_VERSION = "Pupil"
MODEL_REVISION = "pupil-analytical-complex-v1"


@dataclass(frozen=True)
class DistributedContext:
    distributed: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def initialize_distributed() -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if not torch.cuda.is_available():
        if distributed:
            raise RuntimeError("Multi-process training requires CUDA/NCCL")
        return DistributedContext(False, 0, 0, 1, torch.device("cpu"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if distributed:
        os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        kwargs = dict(backend="nccl", init_method="env://", timeout=timedelta(minutes=15))
        if "device_id" in inspect.signature(dist.init_process_group).parameters:
            kwargs["device_id"] = device
        dist.init_process_group(**kwargs)
    return DistributedContext(distributed, rank, local_rank, world_size, device)


def finalize_distributed(context: DistributedContext) -> None:
    if context.distributed and dist.is_initialized():
        dist.destroy_process_group()


def seed_everything(seed: int, rank: int = 0) -> None:
    value = seed + rank
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(value)


def configure_model_memory_format(model: torch.nn.Module) -> torch.nn.Module:

    model.to(memory_format=torch.channels_last)
    return model


class ModelEMA:


    def __init__(self, model: torch.nn.Module, decay: float = 0.9998) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f"ema decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for param in self.module.parameters():
            param.requires_grad_(False)
        self._ema_params = list(self.module.parameters())
        self._model_params = list(model.parameters())

    @torch.no_grad()
    def update(self, model: torch.nn.Module | None = None) -> None:
        self.updates += 1
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        src_params = self._model_params if model is None else list(model.parameters())
        torch._foreach_lerp_(self._ema_params, src_params, 1.0 - decay)

    def load_state_dict(self, state: dict, *, updates: int = 0) -> None:
        self.module.load_state_dict(state, strict=True)
        self.updates = int(updates)


def topk_correct(logits: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    matches = logits.topk(5, dim=1).indices.eq(targets[:, None])
    return matches[:, :1].sum(), matches.sum()


class MetricTotals:
    def __init__(self, device: torch.device) -> None:
        self.values = torch.zeros(4, dtype=torch.float64, device=device)

    def update(self, loss: torch.Tensor, top1: torch.Tensor, top5: torch.Tensor, samples: int) -> None:
        self.values[0].add_(loss.detach().to(torch.float64) * samples)
        self.values[1].add_(top1.to(torch.float64))
        self.values[2].add_(top5.to(torch.float64))
        self.values[3].add_(samples)

    def synchronize(self, distributed: bool) -> Dict[str, float]:
        if distributed:
            dist.all_reduce(self.values, op=dist.ReduceOp.SUM)
        loss_sum, top1, top5, samples = self.values.tolist()
        denom = max(samples, 1.0)
        return {"loss": loss_sum / denom, "top1": 100.0 * top1 / denom, "top5": 100.0 * top5 / denom, "samples": int(samples)}


def write_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Pupil-2.0 on ImageNet-1K")
    p.add_argument("--data", default="")
    p.add_argument("--output", default=None)
    p.add_argument("--variant", default="nano", choices=MODEL_CONFIGS)
    p.add_argument("--ablation", choices=ABLATIONS, default="full")
    p.add_argument("--num-classes", type=int, default=1000)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=64, help="per GPU")
    p.add_argument("--workers", type=int, default=8, help="per GPU")
    p.add_argument("--accumulation-steps", type=int, default=1)
    p.add_argument("--base-lr", type=float, default=1e-3)
    p.add_argument("--reference-batch-size", type=int, default=1024)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=float, default=20.0)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--drop-path", type=float, default=None)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--auto-augment", type=str, default="rand-m9-mstd0.5-inc1")
    p.add_argument("--color-jitter", type=float, default=0.4)
    p.add_argument("--reprob", type=float, default=0.25)
    p.add_argument("--remode", type=str, default="pixel", choices=("pixel", "const", "rand"))
    p.add_argument("--recount", type=int, default=1)
    p.add_argument("--mixup", type=float, default=0.8)
    p.add_argument("--cutmix", type=float, default=1.0)
    p.add_argument("--mix-probability", type=float, default=1.0)
    p.add_argument("--mix-group-size", type=int, default=0)
    p.add_argument("--clip-grad", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--print-freq", type=int, default=100)
    p.add_argument("--save-freq", type=int, help=argparse.SUPPRESS)
    p.add_argument("--resume", default="")
    p.add_argument("--init-from", default="")
    p.add_argument("--rescale-resume-schedule", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--eval-ema", action="store_true")
    p.add_argument("--ema", dest="ema", action="store_true", default=True)
    p.add_argument("--no-ema", dest="ema", action="store_false")
    p.add_argument("--ema-decay", type=float, default=0.9999)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--channels-last", dest="channels_last", action="store_true", default=True)
    p.add_argument("--no-channels-last", dest="channels_last", action="store_false")
    from models import RANGES
    p.add_argument("--range-profile", choices=tuple(RANGES), default="classification")
    p.add_argument("--triton", action="store_true")
    p.add_argument("--compile", dest="compile", action="store_true", default=True)
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--compile-scope", default="full", choices=("full",))
    p.add_argument(
        "--compile-mode", default="default",
        choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
    )
    p.add_argument("--prefetch-factor", type=int, default=4)
    p.add_argument("--no-fused-adamw", action="store_true")
    p.add_argument("--no-tf32", action="store_true")
    p.add_argument("--check-finite-every-step", action="store_true")
    p.add_argument("--synthetic-data", action="store_true")
    p.add_argument("--synthetic-train-samples", type=int, default=384)
    p.add_argument("--synthetic-val-samples", type=int, default=96)
    args = p.parse_args(argv)
    if args.output is None:
        args.output = f"runs/nano_{args.ablation}"
    if args.drop_path is None:
        args.drop_path = MODEL_CONFIGS[args.variant].drop_path
    return args


def save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, device: torch.device) -> dict:
    return torch.load(Path(path).expanduser(), map_location=device, weights_only=False)


def warm_start_model(path: str, model: torch.nn.Module, device: torch.device):
    ckpt = load_checkpoint(path, torch.device("cpu"))
    if "model_revision" in ckpt and ckpt["model_revision"] != MODEL_REVISION:
        raise ValueError("Incompatible pupil outputs. Start a new training run.")
    return model.load_state_dict(ckpt.get("model", ckpt), strict=True)


def restore_checkpoint(path, model, optimizer, scheduler, args, device, ema=None):

    ckpt = load_checkpoint(path, torch.device("cpu"))
    if ckpt.get("model_version") != MODEL_VERSION:
        raise ValueError(f"resume checkpoint is not {MODEL_VERSION}")
    if ckpt.get("model_revision") != MODEL_REVISION:
        raise ValueError(
            f"checkpoint uses a different {MODEL_VERSION} model recipe; "
            "use a matching checkpoint or a new output directory"
        )
    saved_args = ckpt.get("args", {})
    if saved_args.get("range_profile","classification") != args.range_profile:
        raise ValueError("Range profile changed. Use a warm start for transfer.")
    if saved_args.get("ablation") != args.ablation:
        raise ValueError("Ablation mismatch in checkpoint")
    if saved_args.get("variant") != args.variant:
        raise ValueError(f"resume variant mismatch: checkpoint={saved_args.get('variant')!r}, requested={args.variant!r}")
    if not args.eval:
        for key in ("base_lr", "min_lr", "drop_path"):
            if saved_args.get(key) != getattr(args, key):
                raise ValueError(
                    f"resume {key} mismatch: checkpoint={saved_args.get(key)!r}, "
                    f"requested={getattr(args, key)!r}; use the original training script or start a new run"
                )
    model_state = ckpt.pop("model")
    ema_state = ckpt.pop("ema_model", None)
    if args.eval and getattr(args, "eval_ema", False):
        if ema_state is None:
            raise ValueError("checkpoint does not contain 'ema_model' for --eval-ema")
        model.load_state_dict(ema_state, strict=True)
    else:
        model.load_state_dict(model_state, strict=True)
    if not args.eval:
        optimizer.load_state_dict(ckpt.pop("optimizer"))
        scheduler.load_state_dict(ckpt.pop("scheduler"))
        if ema is not None:
            ema.load_state_dict(ema_state if ema_state is not None else model.state_dict(), updates=ckpt.get("ema_updates", 0) if ema_state is not None else 0)
    else:
        ckpt.pop("optimizer", None)
        ckpt.pop("scheduler", None)
    return ckpt
