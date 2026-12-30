from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
from data.datasets import DATASETS

ZERO_SHOT_TARGETS = {'WV3': 'WV2', 'QB': 'GF', 'GF': 'QB'}


def run_post_training(sensor, checkpoint, device, threads=2, output_dir=None,
                      rr_data=None, full_data=None, zero_shot_data=None):
    sensor = sensor.upper()
    target = ZERO_SHOT_TARGETS[sensor]
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Best checkpoint missing: {checkpoint}')
    output_dir = Path(output_dir or checkpoint.parent / 'evaluation').resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rr_data = Path(rr_data or DATASETS[sensor]['test']).resolve()
    full_data = Path(full_data or DATASETS[sensor]['full']).resolve()
    zero_shot_data = Path(zero_shot_data or DATASETS[target]['test']).resolve()
    entry = 'train_wv3' if sensor == 'WV3' else f'train_{sensor}'
    common = ['--checkpoint', str(checkpoint), '--device', str(device)]
    jobs = [
        ('rr', [f'{entry}/testing.py', *common, '--data', str(rr_data),
                '--threads', str(threads), '--output', str(output_dir / 'rr' / 'summary.json')]),
        ('full', [f'{entry}/testing_full.py', *common, '--data', str(full_data),
                  '--output_dir', str(output_dir / 'full')]),
        (f'zero_shot_{target.lower()}', [f'{entry}/testing.py', *common,
                  '--test-sensor', target, '--data', str(zero_shot_data),
                  '--threads', str(threads), '--output', str(output_dir / f'zero_shot_{target.lower()}' / 'summary.json')]),
    ]
    report = dict(source_sensor=sensor, zero_shot_target=target, checkpoint=str(checkpoint), jobs=[])
    for name, arguments in jobs:
        command = [sys.executable, str(PROJECT_DIR / arguments[0]), *arguments[1:]]
        log = output_dir / f'{name}.log'
        print(f'===> Post-training evaluation: {sensor} {name}; log={log}', flush=True)

        with log.open('w', encoding='utf-8') as stream:
            result = subprocess.run(command, cwd=PROJECT_DIR, stdout=stream, stderr=subprocess.STDOUT,
                                    encoding='utf-8', env=_evaluation_environment())
        status = dict(name=name, status='passed' if result.returncode == 0 else 'failed',
                      returncode=result.returncode, log=str(log), command=command)
        summary_path = output_dir / name / 'summary.json'
        if result.returncode == 0 and summary_path.is_file():
            status['metrics'] = json.loads(summary_path.read_text(encoding='utf-8'))
        report['jobs'].append(status)
        (output_dir / 'evaluation_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(f'===> {name}: {status["status"]}', flush=True)
    failed = [job['name'] for job in report['jobs'] if job['status'] == 'failed']
    if failed:
        raise RuntimeError(f'Post-training evaluation failed for {failed}; see {output_dir / "evaluation_summary.json"}')
    return report


def _evaluation_environment():
    import os
    return dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
