import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from data.datasets import Dataset_Pro_h5, DATASETS
from engine.runtime import checkpoint_dir, load_model
from data.metrics import RR_PROTOCOL, rr_metrics

def main(sensor='WV3', noise_std=0.0, test_sensor=None):
    channels = DATASETS[sensor]['bands']
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=None)
    parser.add_argument('--checkpoint', type=Path, default=checkpoint_dir(sensor) / 'best.pth')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--noise-std', type=float, default=noise_std)
    parser.add_argument('--test-sensor', choices=tuple(DATASETS), default=test_sensor or sensor)
    parser.add_argument('--output', type=Path, default=None, help='save RR metrics as JSON')
    args = parser.parse_args()
    args.data = args.data or DATASETS[args.test_sensor]['test']
    if args.noise_std < 0 or args.threads < 0:
        parser.error('noise-std and threads must be non-negative')
    if DATASETS[args.test_sensor]['bands'] != channels:
        parser.error('source checkpoint and target sensor must have the same number of bands')
    torch.manual_seed(2026)
    device = torch.device(args.device)
    model = load_model(args.checkpoint, channels, device)
    dataset = Dataset_Pro_h5(args.data, raw_dn_range=2047)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.threads)
    totals = np.zeros(3, dtype=np.float64)
    count = 0
    with torch.inference_mode():
        for target, _, lms, pan in loader:
            lms, pan = (lms.to(device), pan.to(device))
            if args.noise_std:
                lms = (lms + args.noise_std * torch.randn_like(lms)).clamp(0, 1)
                pan = (pan + args.noise_std * torch.randn_like(pan)).clamp(0, 1)
            output = model(lms, pan).clamp(0, 1).cpu().numpy()
            target = target.numpy()
            for prediction, reference in zip(output, target):
                totals += rr_metrics(prediction, reference)
                count += 1
    if not count:
        raise ValueError('Empty test dataset')
    print(f'PSNR={totals[0] / count:.4f} ERGAS={totals[1] / count:.4f} SAM={totals[2] / count:.4f}')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(metric_protocol=RR_PROTOCOL, source_sensor=sensor, target_sensor=args.test_sensor,
            zero_shot=sensor != args.test_sensor, checkpoint=str(args.checkpoint.resolve()),
            data=str(args.data.resolve()), samples=count, psnr=totals[0] / count,
            ergas=totals[1] / count, sam=totals[2] / count), indent=2), encoding='utf-8')
if __name__ == '__main__':
    main()
