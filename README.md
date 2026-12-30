<div align="center">

# Seeing Through the Pupil

### Analytical Complex Filtering from Image Fusion to Visual Representation

[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/Gang-ww/Seeing-Through-the-Pupil?label=Weights&color=2ea44f)](https://github.com/Gang-ww/Seeing-Through-the-Pupil/releases/tag/v1.0.0)

**Zhenggang Wang**, **Wu Wang**, **Liangjian Deng**, **Taixiang Jiang**, **Haibin Ling**

[Overview](#overview) | [Visualizations](#mechanistic-analysis--visualizations) | [Model Zoo](#model-zoo--pretrained-weights) | [Installation](#installation) | [Quickstart](#quickstart)

<br/>

<img src="assets/teaser.png" alt="Seeing Through the Pupil Overview" width="96%"/>

</div>

---

## Overview

Official PyTorch implementation and pretrained weights for **Seeing Through the Pupil: Analytical Complex Filtering from Image Fusion to Visual Representation** (extending our preliminary conference paper **ABFNet**).

**Pupil** is a continuous analytical complex filtering operator for spectral token mixing. Rather than applying spatial operators over spectrum bins or storing fixed-grid complex weight tables, a lightweight parameter generator predicts 12 physically interpretable parameters per channel to evaluate a closed-form complex transfer function directly on normalized frequency coordinates:

$$\mathcal{P}(u, v) = M(u, v)\,e^{i\phi(u, v)}, \qquad |e^{i\phi(u, v)}| \equiv 1.$$

Embedded in a single dual-scale gated MetaFormer block, the same operator instantiates both native-resolution multi-satellite pansharpening (**Pupil-Pan**) and four-stage hierarchical visual backbones (**Pupil-N / T / S**) across supervised classification, dense segmentation and detection, and self-supervised representation learning.

<p align="center">
  <img src="assets/architecture.png" alt="Pupil Architecture" width="96%"/>
  <br/>
  <em>Unified analytical complex pupil operator, dual-scale gated spectral block, and hierarchical backbone instantiations.</em>
</p>

### Key Properties

- **Exact Polar Magnitude-Phase Decoupling**: Combines a super-elliptical $q$-Butterworth radial basis with a quadratic Bernstein three-band gain $M(u, v)$ and an odd-symmetric unit-modulus all-pass phase $e^{i\phi(u, v)}$, preserving unit modulus at arbitrary spatial resolutions without frequency-grid interpolation.
- **Unified Across Pixel Fusion and Semantic Recognition**: One spectral block covers native-resolution multi-satellite pansharpening (`Pupil-Pan`), ImageNet-1K classification (`Pupil-N/T/S`), ADE20K segmentation, COCO detection and instance segmentation, and ImageNet-100 DINO self-supervised learning.
- **Directly Observable Spectral Primitives**: Every predicted filter parameter carries an explicit physical meaning (cutoff scales, orientation, super-elliptical shape $p$, tail roll-off $q$, sub-band gains, and directional phase), enabling direct inspection of learned spectral behaviors across depth and tasks.
- **Custom Triton Kernels**: Includes fused analytical pupil modulation and local window spectral operators in `classification/models/fused_ops.py` for high-throughput training and inference.

---

## Mechanistic Analysis & Visualizations

### Cross-Resolution Magnitude-Phase Stability

Unlike discrete frequency-table backbones whose bilinear real/imaginary interpolation contracts unit-modulus phase vectors under resolution shifts, continuous evaluation of $\mathcal{P}(u, v)$ preserves exact polar decoupling from $192\times 192$ to $512\times 512$ without fine-tuning:

<p align="center">
  <img src="assets/cross_resolution.png" alt="Cross-Resolution Transfer Audit" width="94%"/>
</p>

### Global Effective Receptive Field & Anti-Over-Smoothing Frontier

Evaluated at $672\times 672$ (ERF) and $224\times 224$ ($\Delta\log\mathrm{Amp}$) across ten pretrained vision backbones without fine-tuning, **Pupil-T** achieves broad, uniform corner-to-corner global reach while mitigating deep low-pass over-smoothing:

<p align="center">
  <img src="assets/erf_pareto.png" alt="ERF Density and Anti-Over-Smoothing Pareto Frontier" width="96%"/>
</p>

---

## Repository Structure

```text
Seeing-Through-the-Pupil/
├── assets/            # Overview, architecture, and mechanistic analysis figures
├── classification/    # Pupil-N/T/S backbones, ImageNet-1K training, component & branch ablations, ERF/resolution eval
├── downstream/        # ADE20K (Semantic FPN, UPerNet) & COCO 2017 (Mask R-CNN 1x / 3x MS) configs and backbone wrapper
├── ssl_dino/          # Controlled ImageNet-100 two-view DINO pretraining & k-NN / linear probe evaluation
├── pansharpening/     # Pupil-Pan native-resolution pansharpening (WV3, QB, GF2), full-res evaluation, and ablations
└── weights/           # Checkpoints manifest (README.md) & SHA-256 verification file (SHA256SUMS.txt)
```

---

## Model Zoo & Pretrained Weights

All 10 official checkpoints are hosted on [GitHub Releases (`v1.0.0`)](https://github.com/Gang-ww/Seeing-Through-the-Pupil/releases/tag/v1.0.0) with full SHA-256 checksums in [`weights/SHA256SUMS.txt`](weights/SHA256SUMS.txt).

### 1. ImageNet-1K Classification (`Pupil-N / T / S`, `224×224`, `0.875` Crop)

| Model | Params (M) | FLOPs (G) | Top-1 (%) | Checkpoint |
| --- | :---: | :---: | :---: | :---: |
| **Pupil-N** | 12.7 | 1.9 | **81.6** | [pupil_n_in1k.pth](https://github.com/Gang-ww/Seeing-Through-the-Pupil/releases/download/v1.0.0/pupil_n_in1k.pth) |
| **Pupil-T** | 29.8 | 4.7 | **83.3** | [pupil_t_in1k.pth](https://github.com/Gang-ww/Seeing-Through-the-Pupil/releases/download/v1.0.0/pupil_t_in1k.pth) |
| **Pupil-S** | 48.2 | 7.8 | **84.0** | [pupil_s_in1k.pth](https://github.com/Gang-ww/Seeing-Through-the-Pupil/releases/download/v1.0.0/pupil_s_in1k.pth) |

### 2. Dense Prediction & Self-Supervised Learning

| Task | Backbone | Metric | Score | Checkpoint |
| --- | --- | --- | :---: | :---: |
| ADE20K Semantic FPN (80K) | Pupil-T | mIoU (SS) | **47.8** | [pupil_t_ade20k_fpn.pth](https://github.com/Gang-ww/Seeing-Through-the-Pupil/releases/download/v1.0.0/pupil_t_ade20k_fpn.pth) |
| COCO Mask R-CNN 1× | Pupil-T | APᵇ / APᵐ | **47.0 / 42.4** | [pupil_t_coco_mrcnn_1x.pth](https://github.com/Gang-ww/Seeing-Through-the-Pupil/releases/download/v1.0.0/pupil_t_coco_mrcnn_1x.pth) |
| COCO Mask R-CNN 3× MS | Pupil-T | APᵇ / APᵐ | **48.6 / 43.4** | [pupil_t_coco_mrcnn_3x.pth](https://github.com/Gang-ww/Seeing-Through-the-Pupil/releases/download/v1.0.0/pupil_t_coco_mrcnn_3x.pth) |
| ImageNet-100 DINO (300 ep, 2×224) | Pupil-N | 20-NN / Linear | **77.50 / 81.62** | [pupil_n_dino_in100.pth](https://github.com/Gang-ww/Seeing-Through-the-Pupil/releases/download/v1.0.0/pupil_n_dino_in100.pth) |

### 3. Multi-Satellite Pansharpening (`Pupil-Pan`, `0.30M` Params / `14.30G` FLOPs @ 4-band `256×256`)

| Satellite | Reduced-Res PSNR↑ | ERGAS↓ | SAM↓ | Full-Res HQNR↑ | Checkpoint |
| --- | :---: | :---: | :---: | :---: | :---: |
| WorldView-3 (8-band) | **37.63** | **2.14** | **3.18** | 0.948 | [pupil_pan_wv3.pth](https://github.com/Gang-ww/Seeing-Through-the-Pupil/releases/download/v1.0.0/pupil_pan_wv3.pth) |
| QuickBird (4-band) | 38.54 | 3.52 | **4.08** | 0.874 | [pupil_pan_qb.pth](https://github.com/Gang-ww/Seeing-Through-the-Pupil/releases/download/v1.0.0/pupil_pan_qb.pth) |
| GaoFen-2 (4-band) | **50.34** | **0.72** | **0.86** | 0.937 | [pupil_pan_gf2.pth](https://github.com/Gang-ww/Seeing-Through-the-Pupil/releases/download/v1.0.0/pupil_pan_gf2.pth) |

### Download & Verify Checkpoints

Place downloaded checkpoints according to [`weights/README.md`](weights/README.md) and verify integrity:

```bash
cd weights
sha256sum -c SHA256SUMS.txt
```

---

## Installation

```bash
git clone https://github.com/Gang-ww/Seeing-Through-the-Pupil.git
cd Seeing-Through-the-Pupil

conda create -n pupil python=3.11 -y
conda activate pupil
pip install -r requirements.txt
```

- Tested with PyTorch 2.6+ / 2.8+ and CUDA 12.x (`triton` optional for fused polar complex modulation).
- Downstream segmentation and detection (`downstream/`) additionally require `mmengine`, `mmcv`, `mmseg`, and `mmdet`.

---

## Quickstart

### Minimal Inference Example

```python
import sys, torch
sys.path.insert(0, "classification")
from models.butterflow import build_model

model = build_model(variant="tiny").eval()
ckpt = torch.load("weights/classification/pupil_t_in1k.pth", map_location="cpu", weights_only=False)
state = ckpt.get("ema_model", ckpt.get("model", ckpt))
model.load_state_dict(state, strict=True)

with torch.inference_mode():
    logits = model(torch.randn(1, 3, 224, 224))
```

### 1. ImageNet-1K Classification & Ablations (`classification/`)

```bash
cd classification

# Train Pupil-T (8 GPUs, global batch size 1024, 300 epochs)
VARIANT=tiny DATA_DIR=/path/to/ImageNet bash scripts/train_in1k.sh

# Train Pupil-N 100-epoch ablation
# Supported modes: full | fixed | no_p | no_q | std_bw | isotropic | phase_only | mag_only | only_local | only_global
VARIANT=nano ABLATION=full EPOCHS=100 DATA_DIR=/path/to/ImageNet bash scripts/train_in1k.sh

# Evaluate pretrained Pupil-T on ImageNet-1K validation
python train.py --eval --data /path/to/ImageNet --variant tiny \
  --resume ../weights/classification/pupil_t_in1k.pth
```

### 2. ADE20K & COCO Downstream Tasks (`downstream/`)

```bash
cd downstream

bash scripts/train_ade20k.sh ade20k_semantic_fpn.py
bash scripts/train_coco.sh coco_standard_1x.py
bash scripts/train_coco.sh coco_standard_3x.py
```

### 3. Controlled ImageNet-100 DINO Pretraining (`ssl_dino/`)

```bash
cd ssl_dino

python prepare_imagenet100.py --imagenet-root /path/to/ImageNet --out-dir ./datasets/ImageNet100
DATA_DIR=./datasets/ImageNet100 NPROC=1 BS_PER_GPU=128 EPOCHS=300 bash run_dino.sh pupil_n solo_2view
```

### 4. Multi-Satellite Pansharpening (`pansharpening/`)

```bash
cd pansharpening
export PAN_DATA_ROOT=/path/to/pansharpening_data

# Train & evaluate on WV3 / QB / GF2
python train_wv3/training.py --variant full
python train_wv3/testing.py --checkpoint ../weights/pansharpening/pupil_pan_wv3.pth
python train_wv3/testing_full.py --checkpoint ../weights/pansharpening/pupil_pan_wv3.pth

# Run GF2 component & branch ablations
# Supported variants: full | static_filter | no_p | no_q | std_bw | isotropic | phase_only | amplitude_only | only_local | only_global
python train_GF/training.py --variant full
```

---

## License

This project is released under the [MIT License](LICENSE).
