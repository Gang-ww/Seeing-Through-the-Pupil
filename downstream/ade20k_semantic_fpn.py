import os

custom_imports = dict(imports=["downstream.register"], allow_failed_imports=False)

_base_ = [
    "mmseg::_base_/datasets/ade20k.py",
    "mmseg::_base_/default_runtime.py",
    "mmseg::_base_/schedules/schedule_80k.py",
]

data_root = os.path.expanduser(os.getenv("ADE20K_ROOT", "~/datasets/ade20k/ADEChallengeData2016"))
crop_size = (512, 512)
data_preprocessor = dict(
    type="SegDataPreProcessor",
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size,
)

norm_cfg = dict(type="SyncBN", requires_grad=True)
model = dict(
    type="EncoderDecoder",
    data_preprocessor=data_preprocessor,
    backbone=dict(type="PupilTiny", **(dict(pretrained=os.environ["PRETRAINED_CKPT"]) if os.getenv("PRETRAINED_CKPT") else {})),
    neck=dict(
        type="FPN",
        in_channels=[80, 160, 320, 640],
        out_channels=256,
        num_outs=4,
    ),
    decode_head=dict(
        type="FPNHead",
        in_channels=[256, 256, 256, 256],
        in_index=[0, 1, 2, 3],
        feature_strides=[4, 8, 16, 32],
        channels=128,
        dropout_ratio=0.1,
        num_classes=150,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(type="CrossEntropyLoss", use_sigmoid=False, loss_weight=1.0),
    ),
    train_cfg=dict(),
    test_cfg=(
        dict(mode="slide", crop_size=crop_size, stride=(341, 341))
        if os.environ.get("TEST_MODE", "whole") == "slide"
        else dict(mode="whole")
    ),
)

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    dataset=dict(data_root=data_root),
)
val_dataloader = dict(batch_size=1, num_workers=4, dataset=dict(data_root=data_root))
test_dataloader = val_dataloader

optim_wrapper = dict(
    _delete_=True, type="OptimWrapper",
    optimizer=dict(type="AdamW", lr=1e-4, weight_decay=0.01),
    clip_grad=dict(max_norm=1.0, norm_type=2, error_if_nonfinite=True),
    paramwise_cfg=dict(custom_keys={"backbone":dict(lr_mult=0.5),
                                    "backbone.output_norms":dict(decay_mult=0.)},
                       norm_decay_mult=0., bias_decay_mult=0.),
)
param_scheduler = [
    dict(type="LinearLR", start_factor=1e-6, by_epoch=False, begin=0, end=1500),
    dict(
        type="PolyLR",
        eta_min=0.0,
        power=1.0,
        begin=1500,
        end=80000,
        by_epoch=False,
    ),
]

train_cfg = dict(type="IterBasedTrainLoop", max_iters=80000, val_interval=8000)
default_hooks = dict(
    checkpoint=dict(type="CheckpointHook", by_epoch=False, interval=8000, max_keep_ckpts=1, save_best="mIoU")
)
