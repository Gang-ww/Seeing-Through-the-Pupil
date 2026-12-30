import os
from pathlib import Path

import torch

from model.network import ButterAttention, ARCHITECTURE_VERSION

MODEL_CLASSES = {
    ARCHITECTURE_VERSION: ButterAttention,
}

PROJECT_DIR = Path(__file__).resolve().parents[1]


def public_path(path: str | Path) -> str:

    resolved = Path(path).expanduser().resolve()
    try:
        return resolved.relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return (Path("external") / resolved.name).as_posix()


def checkpoint_dir(sensor: str, variant: str = "full") -> Path:
    base = PROJECT_DIR / "runs" / sensor.lower()
    return base if variant == "full" else base / variant


def atomic_save(record, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(record, temporary)
    os.replace(temporary, path)


def load_model(checkpoint_path: Path, channels: int, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    version = checkpoint.get("architecture_version")
    if version not in MODEL_CLASSES:
        raise ValueError(f"Unsupported checkpoint architecture: {version!r}")
    config = checkpoint["architecture"]
    if config["in_channels_ms"] != channels:
        raise ValueError(f"Checkpoint has {config['in_channels_ms']} bands; requested {channels}")
    model = MODEL_CLASSES[version](**config).to(device)
    model.load_state_dict(checkpoint["f_model_state_dict"], strict=True)
    return model.eval()
