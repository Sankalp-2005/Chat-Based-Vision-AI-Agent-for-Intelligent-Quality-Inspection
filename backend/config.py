from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _get_int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError:
        return default


def _get_float_env(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    project_root: Path
    runtime_dir: Path
    groq_api_key: str | None
    groq_chat_model: str
    groq_transcription_model: str
    cnn_epochs: int
    cnn_batch_size: int
    cnn_image_size: int
    cnn_validation_split: float
    cnn_test_split: float
    cnn_seed: int
    cnn_min_classes: int
    cnn_min_images_per_class: int

    @property
    def groq_configured(self) -> bool:
        return bool(self.groq_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv()

    runtime_dir = Path(os.getenv("APP_RUNTIME_DIR", PROJECT_ROOT / ".runtime")).expanduser()
    if not runtime_dir.is_absolute():
        runtime_dir = PROJECT_ROOT / runtime_dir

    return Settings(
        project_root=PROJECT_ROOT,
        runtime_dir=runtime_dir,
        groq_api_key=os.getenv("GROQ_API_KEY"),
        groq_chat_model=os.getenv("GROQ_CHAT_MODEL", "groq:llama-3.3-70b-versatile"),
        groq_transcription_model=os.getenv("GROQ_TRANSCRIPTION_MODEL", "whisper-large-v3-turbo"),
        cnn_epochs=max(1, _get_int_env("CNN_EPOCHS", 10)),
        cnn_batch_size=max(1, _get_int_env("CNN_BATCH_SIZE", 32)),
        cnn_image_size=max(32, _get_int_env("CNN_IMAGE_SIZE", 224)),
        cnn_validation_split=min(max(_get_float_env("CNN_VALIDATION_SPLIT", 0.2), 0.05), 0.5),
        cnn_test_split=min(max(_get_float_env("CNN_TEST_SPLIT", 0.2), 0.0), 0.5),
        cnn_seed=_get_int_env("CNN_SEED", 123),
        cnn_min_classes=max(2, _get_int_env("CNN_MIN_CLASSES", 2)),
        cnn_min_images_per_class=max(2, _get_int_env("CNN_MIN_IMAGES_PER_CLASS", 5)),
    )
