# ImageNet-100 DINO self-supervised learning

This project trains Pupil-N and comparison backbones with the same DINO code for the controlled comparison in manuscript Table VIII. Published `solo-learn` results are cross-method context, not identical-recipe controls.

## Prepare ImageNet-100

Use the CMC ImageNet-100 synset list in `data/imagenet100_classes.txt`:

```bash
python prepare_imagenet100.py \
  --imagenet-root /path/to/ImageNet \
  --out-dir /path/to/ImageNet100
```

The training script checks that train and validation contain the same 100 synsets.

## Controlled two-view DINO comparison

The default `solo_2view` protocol uses two global 224-pixel crops, no local crops, and a crop scale of 0.08–1.0. Run each backbone with the same global batch size, 400 epochs, augmentation, optimizer, precision and online probe settings:

```bash
DATA_DIR=/path/to/ImageNet100 NPROC=4 BS_PER_GPU=64 bash run_dino.sh pupil_n solo_2view
DATA_DIR=/path/to/ImageNet100 NPROC=4 BS_PER_GPU=64 bash run_dino.sh resnet18 solo_2view
DATA_DIR=/path/to/ImageNet100 NPROC=4 BS_PER_GPU=64 bash run_dino.sh vit_tiny solo_2view
DATA_DIR=/path/to/ImageNet100 NPROC=4 BS_PER_GPU=64 bash run_dino.sh convnext_pico solo_2view
```

Place `dino_in100` beside `classifyPupil`, or set `CLASSIFY108_ROOT` to that directory. If one backbone cannot fit the batch, change the batch for **all** runs or add gradient accumulation consistently before comparing them.

The two-view budget and crop range match the published `solo-learn` ImageNet-100 DINO configuration, but the recipe differs. This code uses AdamW, BF16, 65,536 prototypes, 30-epoch teacher-temperature warmup and teacher momentum 0.996. The published `solo-learn` ResNet-18 DINO configuration uses LARS, FP16, 4,096 prototypes, 50-epoch warmup and momentum 0.9995; the published ViT-T/16 result uses batch 128 and FP32. Therefore the published scores must not be presented as same-recipe baselines.

For an optional multi-crop study, use `multicrop` for **all** backbones (two global 224-pixel crops plus six local 96-pixel crops). This is a separate protocol from Table VIII.

## Evaluation and reporting

For Table VIII, report the **epoch-400 online probe** Top-1 and Top-5 from `metrics.jsonl` / `last.pth`, and state whether the student or teacher probe is used. Apply the same choice to all backbones. Do not choose each backbone's best validation epoch or whichever probe scores higher.

`eval_linear.py` runs an optional 100-epoch offline frozen linear probe and k-NN evaluation. Its results use a different evaluation protocol and should not replace the online probe entries in Table VIII.

## Local smoke test

```bash
pytest -q tests/test_dino_in100.py
```
