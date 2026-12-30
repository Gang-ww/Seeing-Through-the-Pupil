# Pupil Tiny downstream

Run from the Pupil-1.0 root. Use MMEngine 0.10.7, MMDetection 3.3.0,
MMSegmentation 1.2.2 and full MMCV 2.1.0 with ops built for the host
PyTorch and CUDA. Check RoIAlign availability before COCO training.
The default checkpoint is `../weights/classification/pupil_t_in1k.pth`.
PRETRAINED_CKPT can point to another trusted Tiny checkpoint with ema_model.

ADE20K_ROOT defaults to ~/datasets/ade20k/ADEChallengeData2016 with
images/{training,validation} and annotations/{training,validation}.
COCO_ROOT defaults to ~/datasets/coco with train2017, val2017 and both
annotations/instances_{train,val}2017.json files. Wait for transfer verification.

    python -m downstream.smoke
    python -m downstream.train coco_mask_rcnn_1x --check
    torchrun --standalone --nproc_per_node=8 -m downstream.train coco_mask_rcnn_1x

Replace the task with ade20k_semantic_fpn (80k), ade20k_upernet (160k)
or coco_mask_rcnn_3x (36 epochs with multi-scale augmentation).
Use --resume for the latest checkpoint in runs/downstream/<task>.
The check builds the model without starting training.

All recipes use 8 processes with two images each, no accumulation, FP32,
activation checkpointing and four per-pixel LayerNorm outputs at strides
4/8/16/32. ADE uses 512 crops, SyncBN and polynomial decay after 1500 steps.
COCO uses the MMDetection R50 Mask R-CNN template with the entire ResNet
replaced, a 256-channel five-level FPN, RPN, box and mask heads.
AdamW warms up for 1000 updates. Head LR is 1e-4, pretrained backbone
LR is 5e-5. Milestones are 8/11 or 27/33. Monitor pre-clip grad_norm,
loss_rpn_bbox, loss_bbox and loss_mask. Nonfinite gradient norms raise
before optimizer.step. Clipping does not repair nonfinite forward activations.
Best checkpoints use mIoU or bbox AP. The latest regular checkpoint is retained.
