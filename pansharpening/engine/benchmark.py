from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import torch
from model.network import ButterAttention
PROJECT_DIR = Path(__file__).resolve().parents[1]

def get_gpu_info(device: torch.device) -> str:
    return torch.cuda.get_device_name(device)

def measure_performance(model: ButterAttention, ms: torch.Tensor, pan: torch.Tensor, *, device: torch.device, name: str='Pupil-pan', warmup: int=50, repeats: int=100) -> dict[str, float | str]:
    model = model.to(device).eval()
    ms = ms.to(device)
    pan = pan.to(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        _ = model(ms, pan)
    torch.cuda.synchronize(device)
    peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    print(f'[*] Warming up {name} ({warmup} iterations)...')
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(ms, pan)
    torch.cuda.synchronize(device)
    print(f'[*] Testing latency for {name} ({repeats} iterations)...')
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    times_ms: list[float] = []
    with torch.no_grad():
        for _ in range(repeats):
            starter.record()
            _ = model(ms, pan)
            ender.record()
            torch.cuda.synchronize(device)
            times_ms.append(starter.elapsed_time(ender))
    return {'name': name, 'latency_ms': sum(times_ms) / len(times_ms), 'memory_mb': peak_memory_mb}

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Pupil-pan GPU inference benchmark')
    parser.add_argument('--model', type=Path, default=None, help='optional checkpoint path')
    parser.add_argument('--num-channel', type=int, default=4, help='MS spectral channels')
    parser.add_argument('--ms-size', type=int, default=64, help='low-resolution MS height/width')
    parser.add_argument('--scale', type=int, default=4, help='MS-to-PAN spatial scale')
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu', help='CUDA device')
    parser.add_argument('--warmup', type=int, default=50, help='warm-up iterations')
    parser.add_argument('--repeats', type=int, default=100, help='timed iterations')
    return parser

def main() -> None:
    opt = build_parser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required: this benchmark reports CUDA latency and peak memory.')
    if opt.num_channel <= 0 or opt.ms_size <= 0 or opt.scale <= 0:
        raise ValueError('--num-channel, --ms-size, and --scale must all be positive.')
    device = torch.device(opt.device)
    torch.cuda.set_device(device)
    pan_size = opt.ms_size * opt.scale
    print('\n' + '=' * 60)
    print(f'Hardware: {get_gpu_info(device)} ({device})')
    print(f'Test Conditions: BatchSize=1, MS {opt.ms_size}x{opt.ms_size}, PAN {pan_size}x{pan_size}, FP32')
    print('=' * 60 + '\n')
    if opt.model is not None:
        from engine.runtime import load_model
        checkpoint_path = opt.model.expanduser()
        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_DIR / checkpoint_path
        model = load_model(checkpoint_path, opt.num_channel, device)
    else:
        model = ButterAttention(in_channels_ms=opt.num_channel)
        print('[*] Running with random weights (no checkpoint provided).')
    ms_input = torch.randn(1, opt.num_channel, pan_size, pan_size)
    pan_input = torch.randn(1, 1, pan_size, pan_size)
    results = [measure_performance(model, ms_input, pan_input, device=device, name=type(model).__name__, warmup=opt.warmup, repeats=opt.repeats)]
    print(f"\n{'Model':<20} | {'Latency (ms)':<15} | {'Peak Memory (MB)':<18}")
    print('-' * 60)
    for result in results:
        print(f"{result['name']:<20} | {result['latency_ms']:<15.2f} | {result['memory_mb']:<18.2f}")
if __name__ == '__main__':
    main()
