from __future__ import annotations

import math
import json
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel

from data import build_loaders, build_synthetic_loaders
from models import build_model, parameter_count
from training.engine import (
    build_parameter_groups,
    build_scheduler,
    rebuild_resume_scheduler,
    train_one_epoch,
    validate,
)
from training.runtime import (
    MODEL_REVISION,
    MODEL_VERSION,
    ModelEMA,
    configure_model_memory_format,
    finalize_distributed,
    initialize_distributed,
    parse_args,
    restore_checkpoint,
    save_checkpoint,
    seed_everything,
    warm_start_model,
    write_jsonl,
)


def _validate_args(args) -> None:
    if args.image_size != 224:
        raise ValueError("ImageNet-1K training uses 224x224. Other sizes require a window policy.")
    if args.print_freq < 1:
        raise ValueError("--print-freq must be positive")
    if args.accumulation_steps < 1:
        raise ValueError("--accumulation-steps must be >= 1")
    if args.rescale_resume_schedule and (not args.resume or args.eval):
        raise ValueError("--rescale-resume-schedule requires --resume in training mode")
    if args.init_from and args.resume:
        raise ValueError("--init-from and --resume are mutually exclusive")


def _build_data_loaders(args, context):
    if args.synthetic_data:
        return build_synthetic_loaders(args, context)
    if not args.data:
        raise ValueError("--data is required unless --synthetic-data is used")
    return build_loaders(
        root=args.data, image_size=args.image_size, batch_size=args.batch_size, workers=args.workers,
        distributed=context.distributed, rank=context.rank, world_size=context.world_size,
        prefetch_factor=args.prefetch_factor, auto_augment=args.auto_augment, color_jitter=args.color_jitter,
        random_erasing=args.reprob, re_mode=args.remode, re_count=args.recount,
    )


def _wrap_for_training(model, args, context):
    train_model = model
    if context.distributed:
        train_model = DistributedDataParallel(
            model, device_ids=[context.local_rank], output_device=context.local_rank,
            broadcast_buffers=False, find_unused_parameters=False, gradient_as_bucket_view=True,
        )
    if args.compile and context.device.type == "cuda" and not args.eval:

        from models.spectral import SpectralExpertFilter
        for side in (56,28,14,7):
            SpectralExpertFilter._frequency_grid(side,side,context.device)
        torch._dynamo.config.cache_size_limit = 128
        train_model = torch.compile(train_model, mode=args.compile_mode, dynamic=False)
    return train_model


def main() -> None:
    from data.imagenet import VAL_CROP_PCT
    from models import ACTIVE
    args = parse_args()
    keep = ACTIVE[args.ablation]
    args.val_crop_pct = VAL_CROP_PCT
    _validate_args(args)
    context = initialize_distributed()
    seed_everything(args.seed, context.rank)
    torch.backends.cudnn.benchmark = True
    if context.device.type == "cuda" and not args.no_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    output = Path(args.output).expanduser()
    if (output / "last.pth").exists() and not args.resume and not args.eval:
        raise ValueError("output already contains a checkpoint; use --resume or a new directory")

    completed = False
    try:
        train_loader, val_loader, train_sampler = _build_data_loaders(args, context)
        model = build_model(
            num_classes=args.num_classes, variant=args.variant, ablation=args.ablation, drop_path_rate=args.drop_path,
            range_profile=args.range_profile, use_triton=args.triton, dropout=args.dropout, gradient_checkpointing=args.gradient_checkpointing,
        ).to(context.device)
        if args.channels_last and context.device.type == "cuda":
            model = configure_model_memory_format(model)
        parameters = parameter_count(model)

        effective_batch = args.batch_size * context.world_size * args.accumulation_steps
        learning_rate = args.base_lr * effective_batch / args.reference_batch_size
        optimizer = torch.optim.AdamW(
            build_parameter_groups(model, args.weight_decay),
            lr=learning_rate, betas=(args.beta1, args.beta2),
            fused=(context.device.type == "cuda" and not args.no_fused_adamw),
        )
        steps_per_epoch = math.ceil(len(train_loader) / args.accumulation_steps)
        scheduler = build_scheduler(optimizer, steps_per_epoch, args)

        start_epoch, best_top1, best_ema_top1 = 0, -1.0, -1.0
        checkpoint, schedule_rescaled, ema = None, False, None
        if args.init_from:
            incompatible = warm_start_model(args.init_from, model, context.device)
            if context.is_main:
                print(f"[init] {args.init_from} (missing_tensors={len(incompatible.missing_keys)})", flush=True)
        if args.resume:
            if args.ema and not args.eval:
                ema = ModelEMA(model, decay=args.ema_decay)
            checkpoint = restore_checkpoint(args.resume, model, optimizer, scheduler, args, context.device, ema=ema)
            if not args.eval:
                start_epoch = int(checkpoint["epoch"]) + 1
                best_top1 = float(checkpoint.get("best_top1", 0.0))
                best_ema_top1 = float(checkpoint.get("best_ema_top1", -1.0))
                if checkpoint.get("args", {}).get("val_crop_pct", 1.0) != args.val_crop_pct:
                    best_top1 = best_ema_top1 = -1.0
                    if context.is_main:
                        print(f"[validation] crop changed to {args.val_crop_pct}, resetting best scores")
                schedule_rescaled = args.rescale_resume_schedule and (
                    checkpoint.get("optimizer_steps_per_epoch") != steps_per_epoch
                    or checkpoint.get("effective_batch") != effective_batch
                    or scheduler.base_lrs[0] != learning_rate
                )
                if schedule_rescaled:
                    scheduler = rebuild_resume_scheduler(optimizer, steps_per_epoch, args, start_epoch, learning_rate)

        train_model = _wrap_for_training(model, args, context)
        if args.ema and not args.eval and ema is None:
            ema = ModelEMA(model, decay=args.ema_decay)

        if context.is_main:
            output.mkdir(parents=True, exist_ok=True)
            if not args.eval:
                flags = dict(revision=MODEL_REVISION, world_size=context.world_size, effective_batch=effective_batch,
                             torch_version=torch.__version__, cuda_version=torch.version.cuda,
                             bf16=context.device.type=="cuda" and not args.no_bf16,
                             fused_adamw=optimizer.defaults.get("fused"), tf32=torch.backends.cuda.matmul.allow_tf32,
                             triton=args.triton and args.ablation not in ("no_upm", "mag_only"), ablation=args.ablation, channels_last=args.channels_last)
                print(flags,flush=True)
                (output/"config.json").write_text(json.dumps(dict(runtime=flags,args=vars(args)),default=str,indent=2))
            ema_tag = f" | ema={args.ema_decay:g}" if ema is not None else ""
            compile_tag = f" | compile={args.compile_scope}" if (args.compile and context.device.type == "cuda") else ""
            print(
                f"[{MODEL_VERSION}-{args.variant}-{args.ablation}] params={parameters / 1e6:.3f}M | "
                f"gpus={context.world_size} bs={args.batch_size}x{args.accumulation_steps} "
                f"(eff={effective_batch}) | peak_lr={scheduler.base_lrs[0]:.2e}"
                f"{ema_tag}{compile_tag} | epochs={start_epoch}..{args.epochs - 1}",
                flush=True,
            )
            if checkpoint is not None and not args.eval:
                print(
                    f"[resume] ep={start_epoch} best_top1={best_top1:.2f}% "
                    f"scheduler={'rescaled' if schedule_rescaled else 'restored'} "
                    f"step={scheduler.last_epoch} peak_lr={scheduler.base_lrs[0]:.2e}",
                    flush=True,
                )

        if args.eval:
            metrics = validate(train_model, val_loader, args, context)
            if context.is_main:
                print({"validation": metrics})
            completed = True
            return

        del checkpoint
        for epoch in range(start_epoch, args.epochs):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            if context.device.type=="cuda": torch.cuda.reset_peak_memory_stats()
            train_metrics = train_one_epoch(train_model, train_loader, optimizer, scheduler, epoch, args, context, ema=ema)
            if context.device.type=="cuda":
                train_metrics["peak_allocated_gib_rank_local"]=torch.cuda.max_memory_allocated()/2**30
            samples,handles={},[]
            if context.is_main and (epoch==0 or (epoch+1)%10==0 or epoch+1==args.epochs):
                for name,module in model.named_modules():
                    if name.endswith(".filter.predictor.decoder"):
                        def capture(m,inputs,out,key=name):
                            if key not in samples:

                                batch=out.detach()
                                stride=max(1,(batch.shape[0]+127)//128)
                                samples[key]=batch[::stride].reshape(1,-1,len(keep))
                        handles.append(module.register_forward_hook(capture))
            try:
                val_metrics = validate(model, val_loader, args, context)
            finally:
                for handle in handles: handle.remove()
            ema_metrics = validate(ema.module, val_loader, args, context) if ema is not None else None
            if not context.is_main:
                continue

            improved = val_metrics["top1"] > best_top1
            best_top1 = max(best_top1, val_metrics["top1"])
            ema_improved = ema_metrics is not None and ema_metrics["top1"] > best_ema_top1
            if ema_metrics is not None:
                best_ema_top1 = max(best_ema_top1, ema_metrics["top1"])
            lr_now = optimizer.param_groups[0]["lr"]

            record = {
                "epoch": epoch, "ablation": args.ablation, "val_crop_pct": args.val_crop_pct, "train": train_metrics, "validation": val_metrics,

                "best_top1": best_top1, "lr": lr_now,
            }
            if ema_metrics is not None:
                record.update(ema_validation=ema_metrics, best_ema_top1=best_ema_top1)
            from models import decode
            diagnostics={}
            edges={}
            for name,raw in samples.items():
                values=torch.stack(decode(raw.cpu(),args.range_profile,args.ablation),-1).reshape(-1,12)
                stats=torch.quantile(values,torch.tensor([.01,.5,.99]),dim=0).T.tolist()
                indices=[i for i in (0,1,3,4,5,6,7,8) if i in keep]
                logits=raw.cpu().reshape(-1,len(keep))[:,[keep.index(i) for i in indices]]
                cutoff=math.log(19)
                fractions=torch.stack([(logits < -cutoff).float().mean(0),
                                       (logits > cutoff).float().mean(0)],-1)
                edges[name]=dict(zip(["Du Dv theta p n q gl gm gh".split()[i] for i in indices],fractions.tolist()))
                diagnostics[name]=dict(zip("Du Dv theta p n q gl gm gh bu bv alpha".split(),stats))
            if samples:
                write_jsonl(output / "diagnostics.jsonl", {"epoch":epoch,"range_profile":args.range_profile,"validation_crop_pct":args.val_crop_pct,"ablation":args.ablation,
                "rank0_val_first_batch_sampled_p01_p50_p99":diagnostics,
                "rank0_val_first_batch_sampled_sigmoid_outer_5pct_lower_upper":edges})
            write_jsonl(output / "metrics.jsonl", record)

            ema_str = (
                f" | ema {ema_metrics['top1']:6.2f}% (best {best_ema_top1:6.2f}%{' *' if ema_improved else ''})"
                if ema_metrics is not None else ""
            )
            print(
                f"[ep {epoch:03d}/{args.epochs:03d}] train {train_metrics['loss']:.4f} | "
                f"val {val_metrics['loss']:.4f} | top1 {val_metrics['top1']:6.2f}% "
                f"(best {best_top1:6.2f}%{' *' if improved else ''}){ema_str} | "
                f"{train_metrics['throughput_img_s_gpu']:.1f} img/s/GPU | peak {train_metrics.get('peak_allocated_gib_rank_local',0):.2f} GiB | lr {lr_now:.2e} | {train_metrics['seconds']:.0f}s",
                flush=True,
            )

            common_meta = dict(
                epoch=epoch, args=vars(args), parameters=parameters,
                model_version=MODEL_VERSION, model_revision=MODEL_REVISION,
            )
            state = dict(
                **common_meta, model=model.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), best_top1=best_top1, world_size=context.world_size,
                effective_batch=effective_batch, optimizer_steps_per_epoch=steps_per_epoch,
            )
            if ema is not None:
                state.update(ema_model=ema.module.state_dict(), ema_updates=ema.updates, best_ema_top1=best_ema_top1)
            save_checkpoint(output / "last.pth", state)
            if improved:
                save_checkpoint(output / "best.pth", state)
            if ema is not None and ema_improved:
                save_checkpoint(
                    output / "best_ema.pth",
                    dict(**common_meta, model=state["ema_model"], ema_model=state["ema_model"], best_ema_top1=best_ema_top1),
                )
            del state
        completed = True
    finally:
        if completed:
            finalize_distributed(context)


if __name__ == "__main__":
    main()
