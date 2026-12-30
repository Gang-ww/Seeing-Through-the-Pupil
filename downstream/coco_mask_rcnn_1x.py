import os

custom_imports = dict(imports=["downstream.register"], allow_failed_imports=False)

_base_ = [
    "mmdet::_base_/models/mask-rcnn_r50_fpn.py",
    "mmdet::_base_/datasets/coco_instance.py",
    "mmdet::_base_/schedules/schedule_1x.py",
    "mmdet::_base_/default_runtime.py",
]

data_root = os.path.expanduser(os.getenv("COCO_ROOT", "~/datasets/coco")).rstrip("/") + "/"
model = dict(
    data_preprocessor=dict(pad_size_divisor=32),
    backbone=dict(_delete_=True, type="PupilTiny", **(dict(pretrained=os.environ["PRETRAINED_CKPT"]) if os.getenv("PRETRAINED_CKPT") else {})),
    neck=dict(in_channels=[80, 160, 320, 640]),
)

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    dataset=dict(data_root=data_root),
)
val_dataloader = dict(batch_size=1, num_workers=4, dataset=dict(data_root=data_root))
test_dataloader = val_dataloader
val_evaluator = dict(ann_file=data_root + "annotations/instances_val2017.json")
test_evaluator = val_evaluator

optim_wrapper = dict(
    _delete_=True, type="OptimWrapper",
    optimizer=dict(type="AdamW", lr=1e-4, weight_decay=0.05),
    clip_grad=dict(max_norm=1.0, norm_type=2, error_if_nonfinite=True),
    paramwise_cfg=dict(custom_keys={"backbone":dict(lr_mult=0.5),
                                    "backbone.output_norms":dict(decay_mult=0.)},
                       norm_decay_mult=0., bias_decay_mult=0.),
)
max_epochs = 12
train_cfg = dict(max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type="LinearLR", start_factor=0.001, by_epoch=False, begin=0, end=1000),
    dict(
        type="MultiStepLR",
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[8, 11],
        gamma=0.1,
    ),
]
default_hooks = dict(
    checkpoint=dict(type="CheckpointHook", interval=1, max_keep_ckpts=1, save_best="coco/bbox_mAP", rule="greater")
)
