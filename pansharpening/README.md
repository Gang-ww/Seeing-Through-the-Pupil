# Pupil-Pan: Analytical Complex Filtering for Pansharpening

Native-resolution **Pupil-Pan** implementation for multi-satellite remote sensing pansharpening (WorldView-3, QuickBird, GaoFen-2), supporting reduced-resolution (Wald) evaluation, no-reference full-resolution evaluation, and all 8 controlled component ablations.

## Dataset Configuration

Set `PAN_DATA_ROOT` to your local dataset directory (default: `./data`), or pass `--train_data_path` / `--valid_data_path` explicitly.

## Training & Evaluation

```bash
export PAN_DATA_ROOT=/path/to/pansharpening_data

# WorldView-3 (8-band)
python train_wv3/training.py --variant full
python train_wv3/testing.py --checkpoint ../weights/pansharpening/pupil_pan_wv3.pth
python train_wv3/testing_full.py --checkpoint ../weights/pansharpening/pupil_pan_wv3.pth

# QuickBird (4-band)
python train_QB/training.py --variant full
python train_QB/testing.py --checkpoint ../weights/pansharpening/pupil_pan_qb.pth
python train_QB/testing_full.py --checkpoint ../weights/pansharpening/pupil_pan_qb.pth

# GaoFen-2 (4-band) and component ablations
# --variant choices: full | static_filter | no_p | phase_only | std_bw | no_q | isotropic | amplitude_only
python train_GF/training.py --variant full
python train_GF/testing.py --checkpoint ../weights/pansharpening/pupil_pan_gf2.pth
python train_GF/testing_full.py --checkpoint ../weights/pansharpening/pupil_pan_gf2.pth
```
