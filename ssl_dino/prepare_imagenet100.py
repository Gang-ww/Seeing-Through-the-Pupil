from __future__ import annotations

import argparse
import os
from pathlib import Path


DEFAULT_CLASS_LIST = Path(__file__).resolve().parent / "data" / "imagenet100_classes.txt"


def prepare_split(src_split: Path, dst_split: Path, classes: list[str], copy_mode: bool = False) -> tuple[int, int]:
    dst_split.mkdir(parents=True, exist_ok=True)
    linked_classes = 0
    total_images = 0
    for synset in classes:
        src_cls = src_split / synset
        if not src_cls.is_dir():
            raise FileNotFoundError(f"Missing class directory in ImageNet-1K: {src_cls}")
        dst_cls = dst_split / synset
        if copy_mode:
            dst_cls.mkdir(parents=True, exist_ok=True)
            for img in src_cls.iterdir():
                if img.is_file():
                    target = dst_cls / img.name
                    if not target.exists():
                        os.link(img, target)
                    total_images += 1
        else:
            if dst_cls.is_symlink() or dst_cls.exists():
                if dst_cls.is_symlink() and dst_cls.resolve() == src_cls.resolve():
                    pass
                else:
                    raise FileExistsError(f"Destination already exists and differs: {dst_cls}")
            else:
                os.symlink(src_cls.resolve(), dst_cls, target_is_directory=True)
            total_images += sum(1 for p in src_cls.iterdir() if p.is_file())
        linked_classes += 1
    return linked_classes, total_images


def main() -> None:
    parser = argparse.ArgumentParser(description="Create ImageNet-100 symlink directory from ImageNet-1K.")
    parser.add_argument("--imagenet-root", type=Path, required=True, help="Path containing train/ and val/ of ImageNet-1K.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output root for ImageNet-100 (creates train/ and val/).")
    parser.add_argument("--class-list", type=Path, default=DEFAULT_CLASS_LIST)
    parser.add_argument("--hardlink-files", action="store_true", help="Hardlink files instead of symlinking class folders.")
    args = parser.parse_args()

    classes = [line.strip() for line in args.class_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(classes) != 100:
        raise ValueError(f"Expected 100 classes in {args.class_list}, got {len(classes)}")

    for split in ("train", "val"):
        n_cls, n_img = prepare_split(args.imagenet_root / split, args.out_dir / split, classes, copy_mode=args.hardlink_files)
        print(f"[{split}] linked {n_cls} classes, {n_img} images -> {args.out_dir / split}")


if __name__ == "__main__":
    main()
