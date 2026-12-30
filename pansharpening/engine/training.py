from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import math
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from data.datasets import DATASETS, Dataset_Pro_h5
from data.metrics import RR_PROTOCOL, rr_metrics
from engine.runtime import atomic_save, checkpoint_dir
from model.network import ButterAttention, ARCHITECTURE_VERSION
from model.ablations import VARIANTS


def build_parser(sensor='WV3'):
    settings = DATASETS[sensor.upper()]
    parser = argparse.ArgumentParser(description='Pupil-pan per-sensor training')
    parser.add_argument('--train_data_path', '--train-data', '--image_dataset', type=Path, default=settings['train'])
    parser.add_argument('--valid_data_path', '--valid-data', '--test_dataset', type=Path, default=settings['validation'])
    parser.add_argument('--save_folder', '--save-dir', type=Path, default=None)
    parser.add_argument('--nEpochs', '--epochs', type=int, default=350)
    parser.add_argument('--batchSize', '--batch-size', type=int, default=8)
    parser.add_argument('--validation-batch-size', type=int, default=1)
    parser.add_argument('--patch-lr', type=int, default=0, help='Aligned random crop in native MS pixels; 0 disables cropping')
    parser.add_argument('--divisor', type=float, default={"GF":2047.0,"QB":None,"WV3":2047.0}[sensor.upper()], help='Raw DN /2047; QB auto-detects unit data. Override with 1 for normalized files.')
    parser.add_argument('--lr', type=float, default=1.1e-3)
    parser.add_argument('--min-lr', type=float, default=0.0)
    parser.add_argument('--warmup-epochs', type=int, default=0)
    parser.add_argument('--scheduler', choices=('cosine', 'multistep'), default='multistep')
    parser.add_argument('--milestones', type=int, nargs='+', default=[100, 200, 300, 320])
    parser.add_argument('--gamma', type=float, default=0.5)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--augment', action='store_true', default=False, help='optional D4 augmentation; ABFnet default is disabled')
    parser.add_argument('--no-augment', action='store_false', dest='augment')
    parser.add_argument('--channels', type=int, default=48)
    parser.add_argument('--num-groups', type=int, default=7)
    parser.add_argument('--drop-path-rate', type=float, default=0.1)
    parser.add_argument('--ffn-expansion', type=float, default=8/3, help='SwiGLU hidden-width expansion')
    parser.add_argument('--variant', choices=VARIANTS, default='full')
    parser.add_argument('--layer-scale', type=float, default=0.1, help='Initial outer LayerScale; recorded with checkpoint architecture')
    parser.add_argument('--threads', '--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=555)
    parser.add_argument('--snapshots', '--eval-interval', type=int, default=1)
    parser.add_argument('--print-freq', type=int, default=50)
    parser.add_argument('--fast-bs8','--fast-graph', action='store_true', help='CUDA graph + GPU dataset + fused Adam, FP32 only')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--resume', type=Path, default=None)
    parser.add_argument('--amp', action='store_true', default=False, help='optional mixed precision; default training uses FP32')
    parser.add_argument('--no-amp', action='store_false', dest='amp')
    parser.add_argument('--skip-final-eval', action='store_true', help='explicitly skip automatic RR/FULL/zero-shot evaluation')
    parser.add_argument('--rr-data', type=Path, default=None, help='own-sensor RR test data override')
    parser.add_argument('--full-data', type=Path, default=None, help='own-sensor full-resolution test data override')
    parser.add_argument('--zero-shot-data', type=Path, default=None, help='target-sensor RR test data override')
    parser.add_argument('--eval-output-dir', type=Path, default=None)
    return parser


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    totals = np.zeros(4, dtype=np.float64)
    count = 0
    for gt, _, lms, pan in loader:
        gt, lms, pan = (x.to(device, non_blocking=True) for x in (gt, lms, pan))
        out = model(lms, pan)
        if not torch.isfinite(out).all():
            raise FloatingPointError('Nonfinite validation output')
        for prediction, target in zip(out.cpu(), gt.cpu()):
            loss = torch.nn.functional.l1_loss(prediction, target).item()
            prediction, target = prediction.clamp(0, 1).cpu().numpy(), target.cpu().numpy()
            totals += [loss, *rr_metrics(prediction, target)]
            count += 1
    if not count:
        raise ValueError('Empty validation data')
    return dict(zip(('l1', 'psnr', 'ergas', 'sam'), (totals / count).tolist()))


def _augment_d4(gt, lms, pan):

    if random.random() < 0.5:
        gt, lms, pan = gt.flip(-1), lms.flip(-1), pan.flip(-1)
    if random.random() < 0.5:
        gt, lms, pan = gt.flip(-2), lms.flip(-2), pan.flip(-2)
    if gt.shape[-2] == gt.shape[-1]:
        k = random.randint(0, 3)
        if k:
            gt, lms, pan = gt.rot90(k, (-2, -1)), lms.rot90(k, (-2, -1)), pan.rot90(k, (-2, -1))
    return gt, lms, pan


def _build_scheduler(optimizer, args):
    if args.scheduler == 'multistep':
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, args.milestones, args.gamma)
    warmup = max(0, min(args.warmup_epochs, args.nEpochs - 1))
    min_ratio = args.min_lr / args.lr
    cosine_epochs = max(1, args.nEpochs - warmup)

    def lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return 0.1 + 0.9 * (epoch / warmup)
        progress = min(1.0, max(0.0, (epoch - warmup) / cosine_epochs))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main(sensor='WV3'):
    parser = build_parser(sensor)
    args = parser.parse_args()
    if min(args.nEpochs, args.batchSize, args.validation_batch_size, args.snapshots) < 1 or args.threads < 0 or args.lr <= 0 or args.min_lr < 0 or args.warmup_epochs < 0:
        parser.error('epochs, batch sizes, snapshots and learning rate must be positive; workers, min-lr and warmup nonnegative')
    if args.patch_lr < 0 or (args.divisor is not None and (not math.isfinite(args.divisor) or args.divisor <= 0)):
        parser.error('patch-lr must be nonnegative and divisor finite and positive')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    args.save_folder = (args.save_folder or checkpoint_dir(sensor, args.variant)).resolve()
    train_data = Dataset_Pro_h5(args.train_data_path, patch_lr=args.patch_lr, divisor=args.divisor)
    valid_data = Dataset_Pro_h5(args.valid_data_path, divisor=args.divisor)
    if not len(train_data) or not len(valid_data):
        raise ValueError('Training and validation datasets must not be empty')
    bands = DATASETS[sensor]['bands']
    if train_data.lms.shape[1] != bands or valid_data.lms.shape[1] != bands:
        raise ValueError(f'{sensor} requires {bands} MS bands')
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = dict(num_workers=args.threads, pin_memory=device.type == 'cuda')
    train_loader = DataLoader(train_data, batch_size=args.batchSize,
        shuffle=True, generator=generator, **loader_options)
    valid_loader = DataLoader(valid_data, batch_size=args.validation_batch_size,
        shuffle=False, **loader_options)
    model = ButterAttention(in_channels_ms=bands, channels=args.channels, num_groups=args.num_groups,
                     drop_path_rate=args.drop_path_rate,
                     ffn_expansion=args.ffn_expansion, variant=args.variant,
                     layer_scale_init=args.layer_scale).to(device)
    fast = None
    if args.fast_bs8:
        if device.type != 'cuda' or args.amp or args.patch_lr or args.augment:
            raise ValueError('--fast-bs8 requires CUDA, FP32, --patch-lr 0 and no augmentation')
        from engine.fast_bs8 import CachedBatches, FastBackward
        train_loader = CachedBatches(train_data, generator, device, args.batchSize)
        fast = FastBackward(model, args.batchSize)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, fused=True if fast else None)
    scheduler = _build_scheduler(optimizer, args)
    amp = args.amp and device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    grad_clip = args.grad_clip if args.grad_clip and args.grad_clip > 0 else None
    training_protocol = dict(fast_bs8=args.fast_bs8, reference='Pupil-pan original BS8 recipe; Pupil-pan + standard LeFF; no sensor adapter',
        train_data=str(args.train_data_path.resolve()), valid_data=str(args.valid_data_path.resolve()),
        batch_size=args.batchSize, validation_batch_size=args.validation_batch_size,
        seed=args.seed, lr=args.lr, min_lr=args.min_lr, warmup_epochs=args.warmup_epochs,
        scheduler=args.scheduler, milestones=args.milestones, gamma=args.gamma,
        augment=args.augment, fp32=not amp, workers=args.threads, eval_interval=args.snapshots,
        patch_lr=args.patch_lr, divisor=args.divisor, psnr_method=RR_PROTOCOL,
        layer_scale_init=args.layer_scale,
        gradient_clipping=grad_clip, loss='L1 reconstruction only')
    start, best_psnr = 1, float('-inf')
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        if state.get('architecture_version') != ARCHITECTURE_VERSION or state['architecture'] != model.config:
            raise ValueError('Resume checkpoint architecture does not match requested model')
        if state.get('training_protocol') != training_protocol:
            raise ValueError('Resume requires the same training hyperparameters and source files; start a new run for updated settings')
        if state.get('sensor') != sensor:
            raise ValueError('Resume checkpoint sensor does not match')
        model.load_state_dict(state['f_model_state_dict'], strict=True)
        optimizer.load_state_dict(state['optimizer_state_dict'])
        scheduler.load_state_dict(state['scheduler_state_dict'])
        scaler.load_state_dict(state['scaler_state_dict'])
        start, best_psnr = state['epoch'] + 1, state['best_psnr']
        random.setstate(state['random_state'])
        np.random.set_state(state['numpy_state'])
        torch.set_rng_state(state['torch_rng_state'].cpu())
        generator.set_state(state['loader_rng_state'].cpu())
        if device.type == 'cuda' and state.get('cuda_rng_state'):
            saved_cuda = [x.cpu() for x in state['cuda_rng_state']]
            if len(saved_cuda) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(saved_cuda)
            else:
                torch.cuda.set_rng_state(saved_cuda[0], device=device)
    args.save_folder.mkdir(parents=True, exist_ok=True)
    (args.save_folder / 'config.json').write_text(json.dumps({**vars(args), 'sensor': sensor,
        'architecture': model.config, 'architecture_version': ARCHITECTURE_VERSION,
        'training_protocol': training_protocol}, default=str, indent=2), encoding='utf-8')
    print(json.dumps(training_protocol), flush=True)
    print(f'{sensor}: params={sum(p.numel() for p in model.parameters()):,}; FP32={not amp}; loss=L1', flush=True)
    for epoch in range(start, args.nEpochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for step, (gt, _, lms, pan) in enumerate(train_loader, 1):
            gt, lms, pan = (x.to(device, non_blocking=True) for x in (gt, lms, pan))
            if args.augment:
                gt, lms, pan = _augment_d4(gt, lms, pan)
            if fast:
                loss = fast(gt, lms, pan)
            else:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                    loss = torch.nn.functional.l1_loss(model(lms, pan), gt)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch}')
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                if not fast:
                    loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()
            total += loss.detach()*len(gt)
            if step == 1 or (args.print_freq > 0 and step % args.print_freq == 0):
                print(f'epoch={epoch:03d} step={step}/{len(train_loader)} loss={loss.item():.6f} variant={args.variant}', flush=True)

        scheduler.step()
        metrics = None
        is_best = False
        if epoch % args.snapshots == 0 or epoch == args.nEpochs or epoch > args.nEpochs - 30:
            metrics = validate(model, valid_loader, device)
            is_best = metrics['psnr'] >= best_psnr
            best_psnr = max(best_psnr, metrics['psnr'])
        record = dict(architecture_version=ARCHITECTURE_VERSION, architecture=model.config, sensor=sensor,
                      epoch=epoch, best_psnr=best_psnr, validation=metrics, training_protocol=training_protocol,
                      f_model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                      scheduler_state_dict=scheduler.state_dict(), scaler_state_dict=scaler.state_dict(),
                      random_state=random.getstate(), numpy_state=np.random.get_state(),
                      torch_rng_state=torch.get_rng_state(), loader_rng_state=generator.get_state(),
                      cuda_rng_state=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None)
        with (args.save_folder/'metrics.jsonl').open('a') as log:
            print(json.dumps(dict(epoch=epoch,metric_protocol=RR_PROTOCOL,train_l1=float(total/len(train_data)),validation=metrics,
                best_psnr=best_psnr if math.isfinite(best_psnr) else None,
                lr=optimizer.param_groups[0]['lr'],updates=epoch*len(train_loader))),file=log)
        atomic_save(record, args.save_folder / 'latest.pth')
        if is_best:
            atomic_save(record, args.save_folder / 'best.pth')
        print(f'epoch={epoch:03d} train_l1={(total / len(train_data)).item():.6f} validation={metrics} best={best_psnr:.4f} lr={optimizer.param_groups[0]["lr"]:.3e}', flush=True)

    if not args.skip_final_eval:

        del fast, model, optimizer, scheduler, scaler, train_loader, valid_loader, train_data, valid_data
        if 'record' in locals():
            del record
        if 'state' in locals():
            del state
        if 'loss' in locals():
            del loss, gt, lms, pan
        import gc
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        from engine.post_training import run_post_training
        run_post_training(sensor, args.save_folder / 'best.pth', device, args.threads,
                          args.eval_output_dir, args.rr_data, args.full_data, args.zero_shot_data)


if __name__ == '__main__':
    main()
