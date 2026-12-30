from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
VAL_CROP_PCT = 0.875
IMAGENET_STD = (0.229, 0.224, 0.225)


class DistributedEvalSampler(Sampler[int]):


    def __init__(self, dataset: Dataset, num_replicas: int, rank: int) -> None:
        self.start = math.floor(len(dataset) * rank / num_replicas)
        self.end = math.floor(len(dataset) * (rank + 1) / num_replicas)

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.start, self.end))

    def __len__(self) -> int:
        return self.end - self.start


def build_transforms(
    image_size: int = 224,
    *,
    auto_augment: str = "rand-m9-mstd0.5-inc1",
    color_jitter: float = 0.4,
    random_erasing: float = 0.25,
    re_mode: str = "pixel",
    re_count: int = 1,
    randaugment_magnitude: int = 9,
) -> Tuple[transforms.Compose, transforms.Compose]:
    try:
        from timm.data import create_transform
    except ImportError:
        create_transform = None

    if create_transform is not None:
        train_transform = create_transform(
            input_size=image_size,
            is_training=True,
            color_jitter=color_jitter if color_jitter > 0 else None,
            auto_augment=auto_augment or None,
            interpolation="bicubic",
            re_prob=random_erasing,
            re_mode=re_mode,
            re_count=re_count,
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        )
    else:
        ops = [
            transforms.RandomResizedCrop(image_size, scale=(0.08, 1.0), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(),
        ]
        if auto_augment:
            ops.append(transforms.RandAugment(num_ops=2, magnitude=randaugment_magnitude))
        if color_jitter > 0:
            ops.append(transforms.ColorJitter(color_jitter, color_jitter, color_jitter))
        ops.extend([
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(
                p=random_erasing, scale=(0.02, 0.33), ratio=(0.3, 3.3),
                value="random" if re_mode == "pixel" else 0,
            ),
        ])
        train_transform = transforms.Compose(ops)

    validation_transform = transforms.Compose([
        transforms.Resize(int(round(image_size / VAL_CROP_PCT)), interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_transform, validation_transform


def build_datasets(root: str, image_size: int = 224, **transform_kwargs) -> Tuple[datasets.ImageFolder, datasets.ImageFolder]:
    base = Path(root).expanduser()
    train_root, val_root = base / "train", base / "val"
    missing = [str(p) for p in (train_root, val_root) if not p.is_dir()]
    if missing:
        raise FileNotFoundError(
            f"ImageNet must be extracted into class folders; missing: {', '.join(missing)}. "
            "Run prepare_imagenet.py after placing the official devkit archive beside the train and validation archives."
        )
    train_tf, val_tf = build_transforms(image_size=image_size, **transform_kwargs)
    train_ds = datasets.ImageFolder(train_root, transform=train_tf)
    val_ds = datasets.ImageFolder(val_root, transform=val_tf)
    if len(train_ds.classes) != 1000:
        raise RuntimeError(f"Expected 1000 training classes, found {len(train_ds.classes)}")
    if train_ds.class_to_idx != val_ds.class_to_idx:
        raise RuntimeError("Training and validation class mappings differ")
    return train_ds, val_ds


def _make_loaders(
    train_dataset: Dataset,
    validation_dataset: Dataset,
    batch_size: int,
    workers: int,
    distributed: bool,
    rank: int,
    world_size: int,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 4,
) -> Tuple[DataLoader, DataLoader, Optional[DistributedSampler]]:
    train_sampler = (
        DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
        if distributed else None
    )
    val_sampler = DistributedEvalSampler(validation_dataset, num_replicas=world_size, rank=rank) if distributed else None
    common = dict(num_workers=workers, pin_memory=pin_memory and torch.cuda.is_available())
    if workers > 0 and prefetch_factor > 0:
        common["prefetch_factor"] = prefetch_factor
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=train_sampler, shuffle=train_sampler is None,
        drop_last=True, persistent_workers=persistent_workers and workers > 0, **common,
    )
    val_loader = DataLoader(
        validation_dataset, batch_size=batch_size, sampler=val_sampler, shuffle=False,
        drop_last=False, persistent_workers=persistent_workers and workers > 0, **common,
    )
    return train_loader, val_loader, train_sampler


def build_loaders(
    root: str,
    image_size: int,
    batch_size: int,
    workers: int,
    distributed: bool,
    rank: int,
    world_size: int,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 4,
    **transform_kwargs,
) -> Tuple[DataLoader, DataLoader, Optional[DistributedSampler]]:
    train_ds, val_ds = build_datasets(root, image_size, **transform_kwargs)
    return _make_loaders(
        train_ds, val_ds, batch_size, workers, distributed, rank, world_size,
        pin_memory, persistent_workers, prefetch_factor,
    )


class SyntheticImageNet(Dataset):
    def __init__(self, samples: int, image_size: int, seed: int, classes: int = 1000) -> None:
        self.samples, self.image_size, self.seed, self.classes = samples, image_size, seed, classes

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, index: int):
        gen = torch.Generator().manual_seed(self.seed + index)
        return torch.randn(3, self.image_size, self.image_size, generator=gen), index % self.classes


def build_synthetic_loaders(args, context):
    train_set = SyntheticImageNet(args.synthetic_train_samples, args.image_size, args.seed, args.num_classes)
    val_set = SyntheticImageNet(args.synthetic_val_samples, args.image_size, args.seed + 1_000_000, args.num_classes)
    return _make_loaders(
        train_set, val_set, args.batch_size, args.workers,
        context.distributed, context.rank, context.world_size, persistent_workers=False,
    )
