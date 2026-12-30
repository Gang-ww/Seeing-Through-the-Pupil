from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

from augmentations import IMAGENET_MEAN, IMAGENET_STD, build_eval_transform
from ssl_models import build_backbone, list_backbones


@torch.no_grad()
def extract_features(backbone: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    backbone.eval()
    feats, labels = [], []
    for imgs, y in loader:
        f = F.normalize(backbone(imgs.to(device, non_blocking=True)).float(), dim=-1)
        feats.append(f.cpu())
        labels.append(y)
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def knn_evaluate(
    train_feats: torch.Tensor, train_labels: torch.Tensor, val_feats: torch.Tensor, val_labels: torch.Tensor, k: int = 20, T: float = 0.07
) -> tuple[float, float]:
    num_classes = int(train_labels.max().item()) + 1
    sim = val_feats @ train_feats.t()
    topk_sim, topk_idx = sim.topk(k, dim=-1)
    retrieved = train_labels[topk_idx]
    weights = (topk_sim / T).exp()
    probs = torch.zeros(val_feats.size(0), num_classes)
    probs.scatter_add_(1, retrieved, weights)
    _, pred = probs.topk(5, dim=1)
    correct = pred.eq(val_labels.view(-1, 1).expand_as(pred))
    top1 = 100.0 * correct[:, :1].any(dim=1).float().mean().item()
    top5 = 100.0 * correct[:, :5].any(dim=1).float().mean().item()
    return top1, top5


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline frozen linear probe and k-NN on ImageNet-100.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--backbone", type=str, default=None, choices=list_backbones())
    parser.add_argument("--use-student", action="store_true", help="Evaluate student instead of EMA teacher.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    bb_name = args.backbone or ckpt.get("backbone", "pupil_n")
    backbone, embed_dim = build_backbone(bb_name, drop_path_rate=0.0)

    state_src = ckpt["student"] if args.use_student else ckpt["teacher"]
    bb_state = {k[len("backbone.") :]: v for k, v in state_src.items() if k.startswith("backbone.")}
    backbone.load_state_dict(bb_state, strict=True)
    backbone.to(device).eval()
    for p in backbone.parameters():
        p.requires_grad = False

    eval_tf = build_eval_transform(224)
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    train_eval_ds = ImageFolder(args.data_dir / "train", transform=eval_tf)
    train_ds = ImageFolder(args.data_dir / "train", transform=train_tf)
    val_ds = ImageFolder(args.data_dir / "val", transform=eval_tf)
    num_classes = len(val_ds.classes)

    train_eval_loader = DataLoader(train_eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)

    tr_f, tr_y = extract_features(backbone, train_eval_loader, device)
    va_f, va_y = extract_features(backbone, val_loader, device)
    knn1, knn5 = knn_evaluate(tr_f, tr_y, va_f, va_y, k=20, T=0.07)
    print(f"[k-NN@20] Top-1={knn1:.2f}%, Top-5={knn5:.2f}%", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    head = nn.Linear(embed_dim, num_classes).to(device)
    opt = torch.optim.SGD(head.parameters(), lr=args.lr * args.batch_size / 256.0, momentum=0.9, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best1, best5 = 0.0, 0.0
    for ep in range(args.epochs):
        head.train()
        for imgs, y in train_loader:
            imgs, y = imgs.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.no_grad():
                feats = backbone(imgs).float()
            loss = F.cross_entropy(head(feats), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        if (ep + 1) % 10 == 0 or ep + 1 == args.epochs:
            head.eval()
            c1 = c5 = tot = 0
            with torch.no_grad():
                for imgs, y in val_loader:
                    imgs, y = imgs.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    logits = head(backbone(imgs).float())
                    _, pred = logits.topk(5, dim=1)
                    corr = pred.eq(y.view(-1, 1).expand_as(pred))
                    c1 += int(corr[:, :1].sum().item())
                    c5 += int(corr[:, :5].sum().item())
                    tot += y.numel()
            t1, t5 = 100.0 * c1 / tot, 100.0 * c5 / tot
            if t1 > best1:
                best1, best5 = t1, t5
            print(f"[Linear Ep {ep+1:03d}/{args.epochs}] Top-1={t1:.2f}%, Top-5={t5:.2f}% (best={best1:.2f}%)", flush=True)

    print(f"[Offline Linear Final] Best Top-1={best1:.2f}%, Top-5={best5:.2f}%")


if __name__ == "__main__":
    main()
