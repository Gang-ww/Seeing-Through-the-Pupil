import argparse
import os
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["ade20k_semantic_fpn", "ade20k_upernet",
                                         "coco_mask_rcnn_1x","coco_mask_rcnn_3x"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    det = args.task.startswith("coco")
    if det:
        from mmdet.utils import register_all_modules
    else:
        from mmseg.utils import register_all_modules
    from mmengine.config import Config
    from mmengine.runner import Runner
    register_all_modules()
    cfg = Config.fromfile(str(Path(__file__).with_name(args.task+".py")))
    cfg.work_dir = str(Path("runs/downstream")/args.task)
    cfg.resume = args.resume
    world = int(os.getenv("WORLD_SIZE","1"))
    if args.check:
        from mmengine.registry import MODELS
        net = MODELS.build(cfg.model)
        print(type(net).__name__, net.backbone.__class__.__name__, cfg.optim_wrapper)
        return
    if world not in (2, 4, 8):
        parser.error("Recipe uses 8 processes x 2 images. Use --check for a single-process build.")
    cfg.train_dataloader.batch_size = int(os.getenv("PER_GPU_BATCH", 16 // world))
    if os.getenv("COCO_CHECKPOINT_INTERVAL") and det:
        cfg.default_hooks.checkpoint.by_epoch = False
        cfg.default_hooks.checkpoint.interval = int(os.environ["COCO_CHECKPOINT_INTERVAL"])
    cfg.launcher = "pytorch"
    Runner.from_cfg(cfg).train()

if __name__ == "__main__":
    main()
