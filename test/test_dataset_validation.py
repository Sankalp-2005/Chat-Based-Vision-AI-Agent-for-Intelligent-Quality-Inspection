from pathlib import Path

import pytest
from PIL import Image

from backend.packages.ml.dataset_validation import DatasetValidationError, validate_image_dataset


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (24, 24), color=(120, 120, 120)).save(path)


def test_validate_image_dataset_accepts_two_class_dataset(tmp_path: Path) -> None:
    for label in ("good", "bad"):
        for index in range(5):
            _write_image(tmp_path / label / f"{index}.jpg")

    summary = validate_image_dataset(tmp_path)

    assert summary.labels == ["bad", "good"]
    assert summary.image_counts == {"bad": 5, "good": 5}
    assert summary.total_images == 10


def test_validate_image_dataset_rejects_missing_class_folder(tmp_path: Path) -> None:
    for index in range(5):
        _write_image(tmp_path / "only_class" / f"{index}.jpg")

    with pytest.raises(DatasetValidationError, match="at least 2 class folders"):
        validate_image_dataset(tmp_path)


def test_validate_image_dataset_rejects_unreadable_images(tmp_path: Path) -> None:
    for label in ("good", "bad"):
        for index in range(5):
            _write_image(tmp_path / label / f"{index}.jpg")
    (tmp_path / "bad" / "broken.jpg").write_bytes(b"not an image")

    with pytest.raises(DatasetValidationError, match="unreadable image"):
        validate_image_dataset(tmp_path)
