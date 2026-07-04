from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from backend.config import get_settings


SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class DatasetValidationError(ValueError):
    """Raised when a local image dataset cannot be used for training."""


@dataclass(frozen=True)
class DatasetValidationSummary:
    dataset_path: Path
    labels: list[str]
    image_counts: dict[str, int]
    total_images: int


def _is_supported_image_path(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES


def _verify_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
    except (OSError, UnidentifiedImageError):
        return False
    return True


def validate_image_dataset(dataset_path: str | Path) -> DatasetValidationSummary:
    settings = get_settings()
    root = Path(dataset_path)
    if not root.exists() or not root.is_dir():
        raise DatasetValidationError(f"Dataset folder does not exist: {root}")

    class_dirs = sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))
    if len(class_dirs) < settings.cnn_min_classes:
        raise DatasetValidationError(
            f"Dataset must contain at least {settings.cnn_min_classes} class folders."
        )

    image_counts: dict[str, int] = {}
    unreadable: list[Path] = []
    labels: list[str] = []

    for class_dir in class_dirs:
        image_paths = sorted(path for path in class_dir.iterdir() if _is_supported_image_path(path))
        valid_count = 0
        for image_path in image_paths:
            if _verify_image(image_path):
                valid_count += 1
            else:
                unreadable.append(image_path)

        if valid_count < settings.cnn_min_images_per_class:
            raise DatasetValidationError(
                f"Class '{class_dir.name}' has {valid_count} readable image(s); "
                f"at least {settings.cnn_min_images_per_class} are required."
            )

        labels.append(class_dir.name)
        image_counts[class_dir.name] = valid_count

    if unreadable:
        examples = ", ".join(str(path.name) for path in unreadable[:5])
        raise DatasetValidationError(f"Dataset contains unreadable image files: {examples}")

    return DatasetValidationSummary(
        dataset_path=root,
        labels=labels,
        image_counts=image_counts,
        total_images=sum(image_counts.values()),
    )
