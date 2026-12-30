import argparse
import os
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("schedule", choices=["1x", "3x"])
    p.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if os.getenv("PUPIL_TORCHVISION_OPS") == "1":
        import downstream.det_5090
        print("Using torchvision RoIAlign and NMS")
    from mmdet.utils import register_all_modules
    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmengine.registry import MODELS
    register_all_modules()
    name = "coco_standard_" + args.schedule
    cfg = Config.fromfile(str(Path(__file__).with_name(name + ".py")))
    world = int(os.environ.get("WORLD_SIZE", 4 if args.check else 1))
    if world not in (2, 4, 8):
        p.error("Expected 2, 4 or 8 ranks")
    cfg.train_dataloader.batch_size = 16 // world
    cfg.work_dir = "runs/downstream/" + name
    cfg.resume = args.resume
    if args.check:
        net = MODELS.build(cfg.model)
        print(name, sum(t.numel() for t in net.parameters()), cfg.train_dataloader.batch_size, cfg.optim_wrapper, cfg.param_scheduler)
        return
    if not args.resume and (Path(cfg.work_dir) / "last_checkpoint").exists():
        p.error("Existing standard checkpoint in " + cfg.work_dir)
    cfg.launcher = "pytorch"
    Runner.from_cfg(cfg).train()

if __name__ == "__main__":
    main()
