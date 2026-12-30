# Pretrained Weights Manifest

All 10 official best checkpoints are consolidated here with exact SHA-256 hashes recorded in [`SHA256SUMS.txt`](SHA256SUMS.txt).

| File | Task / Model | Key Metrics (Best Checkpoint) | Size |
| --- | --- | --- | :---: |
| `classification/pupil_n_in1k.pth` | ImageNet-1K **Pupil-N** (`12.67M`) | `81.60%` Top-1 (`0.875` crop, 300-ep) | 50.9 MB |
| `classification/pupil_t_in1k.pth` | ImageNet-1K **Pupil-T** (`29.75M`) | `83.25%` Top-1 (`0.875` crop; SHA-256 `3b36a715...c01e832e`, matching Supp. Sec. S4) | 477.0 MB |
| `classification/pupil_s_in1k.pth` | ImageNet-1K **Pupil-S** (`48.24M`, `dp=0.40`) | `83.98%` / `84.0%` Top-1 (`0.875` crop, 300-ep) | 193.2 MB |
| `downstream/pupil_t_ade20k_fpn.pth` | ADE20K **Pupil-T Semantic FPN** | `47.8%` SS mIoU (80K iters) | 144.7 MB |
| `downstream/pupil_t_coco_mrcnn_1x.pth` | COCO 2017 **Pupil-T Mask R-CNN 1×** | `47.0%` $AP^b$ / `42.4%` $AP^m$ | 216.5 MB |
| `downstream/pupil_t_coco_mrcnn_3x.pth` | COCO 2017 **Pupil-T Mask R-CNN 3× MS** | `48.6%` $AP^b$ / `43.4%` $AP^m$ | 252.4 MB |
| `ssl_dino/pupil_n_dino_in100.pth` | ImageNet-100 DINO **Pupil-N** | `77.50%` 20-NN / `81.62%` Linear (300-ep) | 555.4 MB |
| `pansharpening/pupil_pan_wv3.pth` | WV3 **Pupil-Pan** (8-band) | RR PSNR `37.63 dB`, Full-Res HQNR `0.948` | 3.9 MB |
| `pansharpening/pupil_pan_qb.pth` | QB **Pupil-Pan** (4-band) | RR PSNR `38.54 dB`, Full-Res HQNR `0.874` | 3.9 MB |
| `pansharpening/pupil_pan_gf2.pth` | GF2 **Pupil-Pan** (4-band) | RR PSNR `50.34 dB`, Full-Res HQNR `0.937` | 3.9 MB |
