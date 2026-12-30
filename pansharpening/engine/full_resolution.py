from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
from engine.runtime import public_path
import numpy as np
import scipy.io as sio
from PIL import Image
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.nn import Module
from engine.runtime import checkpoint_dir, load_model
from data.metrics import PROTOCOL, qnr
PROJECT_DIR = Path(__file__).resolve().parents[1]
FULL_DATASET = 'GF'
PNG_SAMPLE_INDICES = (44,)
MAT_RESULT_ROOT = PROJECT_DIR / 'test_results_full'
DATASET_BANDS = {'QB': 4, 'GF': 4, 'WV3': 8}
DATASET_SENSORS = {'QB': 'QB', 'GF': 'GF2', 'WV3': 'WV3'}
from data.datasets import FullResolutionDataset, DATASETS

def save_rgb_png(fused: np.ndarray, path: Path) -> None:
    rgb = np.repeat(fused[..., :1], 3, axis=2) if fused.shape[2] < 3 else fused[..., [2, 1, 0]]
    low, high = np.percentile(rgb, (2, 98), axis=(0, 1), keepdims=True)
    rgb = np.where(high > low, (rgb - low) / (high - low), rgb)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(path)

def predict(model: Module, ms: torch.Tensor, pan: torch.Tensor, device: torch.device, tile_size: int) -> torch.Tensor:
    if tile_size <= 0:
        return model(ms.to(device, non_blocking=True), pan.to(device, non_blocking=True)).cpu()
    _, channels, height, width = ms.shape
    if height % tile_size or width % tile_size:
        raise ValueError('Image dimensions must be divisible by --tile_size; use --tile_size 0 for full-frame inference.')
    output = torch.empty((1, channels, height, width), dtype=ms.dtype)
    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            ms_tile = ms[:, :, top:top + tile_size, left:left + tile_size].to(device, non_blocking=True)
            pan_tile = pan[:, :, top:top + tile_size, left:left + tile_size].to(device, non_blocking=True)
            output[:, :, top:top + tile_size, left:left + tile_size] = model(ms_tile, pan_tile).cpu()
    return output

def parse_args(default_dataset=None):
    parser = argparse.ArgumentParser(description='Pupil-pan full-resolution unified HQNR evaluation')
    parser.add_argument('--dataset', choices=tuple(DATASET_BANDS), default=default_dataset or FULL_DATASET, help='Dataset/checkpoint mode. Required for ambiguous 4-band aggregate files.')
    parser.add_argument('--data', default=None, help='Aggregate H5/MAT file or GF-style MAT directory.')
    parser.add_argument('--data_range', type=float, default=None, help='DN range for unnormalised data; defaults to 2047.')
    parser.add_argument('--checkpoint', type=Path, default=None, help='Default: cs_weights/pupil_pan/<dataset-lowercase>/best.pth')
    parser.add_argument('--tile_size', type=int, default=0, help='Non-overlapping inference tile size; set 0 for exact full-frame ButterAttention inference.')
    parser.add_argument('--sensor', default=None, help='QNR sensor; inferred from --dataset when omitted.')
    parser.add_argument('--ratio', type=int, default=4, help='MS-to-PAN scale ratio')
    parser.add_argument('--block_size', type=int, default=32, help='Unified HQNR block size; use 32 for Table 2')
    parser.add_argument('--skip_first', type=int, default=None, help='Leading samples to exclude; bundled QB FULL skips 8 by default.')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output_dir', type=Path, default=None, help='Output directory. Defaults to test_results_full/<dataset-name>.')
    args = parser.parse_args()
    settings = DATASETS[args.dataset]
    if args.data is None:
        args.data = str(settings['full'])
    if args.skip_first is None and Path(args.data).resolve() == settings['full'].resolve():
        args.skip_first = settings['skip_first']
    return args

def main(opt):
    device = torch.device(opt.device)
    dataset = FullResolutionDataset(opt.data, opt.skip_first, opt.data_range)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=device.type == 'cuda')
    channels = dataset[0][0].shape[0]
    if opt.dataset is None:
        if dataset.format == 'mat_directory':
            opt.dataset = 'GF'
        elif channels == 8:
            opt.dataset = 'WV3'
        else:
            raise ValueError('A 4-band aggregate file may be QB or GF; specify --dataset QB or --dataset GF.')
    if channels != DATASET_BANDS[opt.dataset]:
        raise ValueError(f'{public_path(opt.data)} contains {channels} bands, but {opt.dataset} expects {DATASET_BANDS[opt.dataset]}.')
    opt.sensor = opt.sensor or DATASET_SENSORS[opt.dataset]
    checkpoint = opt.checkpoint or checkpoint_dir(opt.dataset) / 'best.pth'
    checkpoint = Path(checkpoint).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {public_path(checkpoint)}. Provide --checkpoint with a matching {channels}-band model.')
    model = load_model(checkpoint, channels, device)
    mat_dir = Path(opt.output_dir).expanduser() if opt.output_dir else MAT_RESULT_ROOT / opt.dataset.lower()
    image_dir = mat_dir / 'preview'
    mat_dir.mkdir(parents=True, exist_ok=True)
    print(f'Loaded {opt.dataset} checkpoint: {public_path(checkpoint)}')
    print(f'Data layout: format={dataset.format}, MS={dataset.ms_shape}, PAN={dataset.pan_shape}, data_range={dataset.data_range:g}')
    print(f'Dataset/checkpoint mode: {opt.dataset}; HQNR sensor: {opt.sensor}')
    print(f'Metric protocol: {PROTOCOL}')
    print(f'Evaluating {len(dataset)}/{dataset.total_length} samples after skipping the first {dataset.skip_first}.')
    if opt.tile_size > 0:
        print('Tile inference is enabled. ButterAttention recomputes global spectral parameters in each tile; use --tile_size 0 for exact full-frame results.')
    totals = np.zeros(3, dtype=np.float64)
    baseline_totals = np.zeros(3, dtype=np.float64)
    raw_min, raw_max, clipped_low, clipped_high, value_count, ms_change = (np.inf, -np.inf, 0, 0, 0, 0.0)
    with torch.inference_mode():
        for sample_count, (ms, pan, lrms) in enumerate(tqdm(loader, desc='Full-resolution testing'), 1):
            output = predict(model, ms, pan, device, opt.tile_size)
            raw_min = min(raw_min, float(output.min()))
            raw_max = max(raw_max, float(output.max()))
            clipped_low += int((output < 0).sum())
            clipped_high += int((output > 1).sum())
            value_count += output.numel()
            fused_tensor = output[0].clamp(0, 1)
            ms_change += float((fused_tensor - ms[0]).abs().sum())
            fused = fused_tensor.permute(1, 2, 0).numpy()
            upms = ms[0].permute(1, 2, 0).numpy()
            lrms_np = lrms[0].permute(1, 2, 0).numpy()
            pan_np = pan[0, 0].numpy()
            totals += qnr(fused, upms, pan_np, opt.sensor, opt.ratio, opt.block_size)
            baseline_totals += qnr(upms, upms, pan_np, opt.sensor, opt.ratio, opt.block_size)
            stem = f'sample_{sample_count:03d}_source_{sample_count + dataset.skip_first:03d}'
            sio.savemat(mat_dir / f'{stem}.mat', {'HRMS': fused, 'LRMS': lrms_np, 'MS': upms, 'pan': pan_np})
            if sample_count in PNG_SAMPLE_INDICES:
                save_rgb_png(fused, image_dir / f'{stem}.png')
    if not len(dataset):
        raise RuntimeError('No full-resolution samples were evaluated.')
    hqnr, dlambda, ds = totals / len(dataset)
    baseline_hqnr, baseline_dlambda, baseline_ds = baseline_totals / len(dataset)
    print(f'HQNR={hqnr:.4f}; D_lambda={dlambda:.4f}; D_s={ds:.4f}')
    print(f'LMS baseline: HQNR={baseline_hqnr:.4f}; D_lambda={baseline_dlambda:.4f}; D_s={baseline_ds:.4f}')
    print('Raw output: [{:.4f}, {:.4f}], clipped below/above={:.2%}/{:.2%}, mean |output-LMS|={:.6f}'.format(raw_min, raw_max, clipped_low / value_count, clipped_high / value_count, ms_change / value_count))
    summary = {'method': type(model).__name__, 'dataset': opt.dataset, 'sensor': opt.sensor, 'samples': len(dataset), 'data': public_path(opt.data), 'checkpoint': public_path(checkpoint), 'metric_protocol': PROTOCOL, 'ratio': opt.ratio, 'block_size': opt.block_size, 'hqnr': float(hqnr), 'd_lambda': float(dlambda), 'd_s': float(ds), 'lms_hqnr': float(baseline_hqnr), 'lms_d_lambda': float(baseline_dlambda), 'lms_d_s': float(baseline_ds)}
    (mat_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'All MAT predictions and summary saved to: {public_path(mat_dir)}')
if __name__ == '__main__':
    main(parse_args())
