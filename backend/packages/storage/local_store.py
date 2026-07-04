from __future__ import annotations

import base64
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.config import get_settings
from backend.packages.utils import zip_folder_to_file

RUNTIME_DIR = get_settings().runtime_dir
THREADS_DIR = RUNTIME_DIR / "threads"
UPLOADS_DIR = RUNTIME_DIR / "uploads"
THREAD_STATE_FILENAME = "thread.json"


for runtime_path in (RUNTIME_DIR, THREADS_DIR, UPLOADS_DIR):
    runtime_path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class StoredDataset:
    name: str
    thread_id: str
    root_dir: Path
    files_dir: Path
    archive_path: Path
    download_path: str


@dataclass(frozen=True)
class StoredModel:
    name: str
    thread_id: str
    root_dir: Path
    model_path: Path
    download_path: str


@dataclass(frozen=True)
class SavedChatMessage:
    role: str
    text: str | None = None
    caption: str | None = None
    image_bytes: bytes | None = None


@dataclass(frozen=True)
class SavedThreadSummary:
    thread_id: str
    updated_at: float
    has_chat_state: bool = False
    label: str | None = None
    preview: str | None = None
    auto_label: bool = True
    messages: list[SavedChatMessage] = field(default_factory=list)
    dataset_name: str | None = None
    dataset_storage_path: str | None = None
    dataset_download_path: str | None = None
    dataset_archive_path: Path | None = None
    cnn_model_name: str | None = None
    cnn_model_storage_path: str | None = None
    cnn_model_download_path: str | None = None
    cnn_model_artifact_path: Path | None = None
    model_accuracy_scores: dict[str, Any] = field(default_factory=dict)
    cnn_labels: list[str] = field(default_factory=list)


def sanitize_name(name: str | None, fallback: str) -> str:
    candidate = (name or "").strip()
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", candidate)
    normalized = normalized.strip("._-")
    return normalized or fallback


def create_upload_workspace(prefix: str = "upload") -> Path:
    safe_prefix = sanitize_name(prefix, "upload")
    counter = 0
    while True:
        suffix = f"-{counter}" if counter else ""
        candidate = UPLOADS_DIR / f"{safe_prefix}{suffix}"
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        counter += 1


def get_thread_root(thread_id: str) -> Path:
    safe_thread_id = sanitize_name(thread_id, "thread")
    root = THREADS_DIR / safe_thread_id
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_thread_dataset_root(thread_id: str, dataset_name: str) -> Path:
    safe_dataset_name = sanitize_name(dataset_name, "dataset")
    return get_thread_root(thread_id) / "datasets" / safe_dataset_name


def get_thread_model_root(thread_id: str, model_name: str) -> Path:
    safe_model_name = sanitize_name(model_name, "model")
    return get_thread_root(thread_id) / "models" / safe_model_name


def _reset_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _write_metadata(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _read_metadata(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {}


def _serialize_chat_message(message: dict[str, Any]) -> dict[str, Any]:
    image_bytes = message.get("image_bytes")
    encoded_image = None
    if isinstance(image_bytes, bytes):
        encoded_image = base64.b64encode(image_bytes).decode("ascii")

    return {
        "role": str(message.get("role") or "assistant"),
        "text": message.get("text"),
        "caption": message.get("caption"),
        "image_base64": encoded_image,
    }


def _deserialize_chat_message(payload: dict[str, Any]) -> SavedChatMessage:
    encoded_image = payload.get("image_base64")
    image_bytes = None
    if isinstance(encoded_image, str) and encoded_image:
        try:
            image_bytes = base64.b64decode(encoded_image.encode("ascii"))
        except (ValueError, OSError):
            image_bytes = None

    return SavedChatMessage(
        role=str(payload.get("role") or "assistant"),
        text=payload.get("text") if isinstance(payload.get("text"), str) else None,
        caption=payload.get("caption") if isinstance(payload.get("caption"), str) else None,
        image_bytes=image_bytes,
    )


def _load_saved_chat(thread_root: Path) -> tuple[dict[str, Any], float, bool]:
    metadata_path = thread_root / THREAD_STATE_FILENAME
    if not metadata_path.exists():
        return {}, thread_root.stat().st_mtime, False

    payload = _read_metadata(metadata_path)
    raw_messages = payload.get("messages")
    messages: list[SavedChatMessage] = []
    if isinstance(raw_messages, list):
        messages = [_deserialize_chat_message(item) for item in raw_messages if isinstance(item, dict)]

    updated_at = payload.get("updated_at")
    if not isinstance(updated_at, (int, float)):
        updated_at = metadata_path.stat().st_mtime

    return (
        {
            "label": payload.get("label") if isinstance(payload.get("label"), str) else None,
            "preview": payload.get("preview") if isinstance(payload.get("preview"), str) else None,
            "auto_label": bool(payload.get("auto_label", True)),
            "messages": messages,
        },
        float(updated_at),
        True,
    )


def save_thread_state(
    thread_id: str,
    *,
    label: str,
    preview: str,
    messages: list[dict[str, Any]],
    updated_at: float,
    auto_label: bool,
) -> None:
    thread_root = get_thread_root(thread_id)
    _write_metadata(
        thread_root / THREAD_STATE_FILENAME,
        {
            "thread_id": thread_id,
            "label": label,
            "preview": preview,
            "auto_label": auto_label,
            "updated_at": updated_at,
            "messages": [_serialize_chat_message(message) for message in messages],
        },
    )


def _get_latest_metadata_path(parent_dir: Path) -> Path | None:
    if not parent_dir.exists():
        return None

    candidates = [path for path in parent_dir.glob("*/metadata.json") if path.is_file()]
    if not candidates:
        return None

    return max(candidates, key=lambda item: item.stat().st_mtime)


def _load_saved_dataset(thread_root: Path) -> tuple[dict[str, Any], float]:
    metadata_path = _get_latest_metadata_path(thread_root / "datasets")
    if metadata_path is None:
        return {}, thread_root.stat().st_mtime

    dataset_root = metadata_path.parent
    dataset_dir_name = dataset_root.name
    payload = _read_metadata(metadata_path)
    dataset_name = str(payload.get("name") or dataset_dir_name)
    files_dir = dataset_root / "files"
    archive_path = dataset_root / "archives" / f"{dataset_dir_name}.zip"

    updated_at_candidates = [thread_root.stat().st_mtime, dataset_root.stat().st_mtime, metadata_path.stat().st_mtime]
    if files_dir.exists():
        updated_at_candidates.append(files_dir.stat().st_mtime)
    if archive_path.exists():
        updated_at_candidates.append(archive_path.stat().st_mtime)

    return (
        {
            "dataset_name": dataset_name,
            "dataset_storage_path": str(files_dir),
            "dataset_download_path": str(archive_path) if archive_path.exists() else None,
            "dataset_archive_path": archive_path if archive_path.exists() else None,
        },
        max(updated_at_candidates),
    )


def _load_saved_model(thread_root: Path) -> tuple[dict[str, Any], float]:
    metadata_path = _get_latest_metadata_path(thread_root / "models")
    if metadata_path is None:
        return {}, thread_root.stat().st_mtime

    model_root = metadata_path.parent
    model_dir_name = model_root.name
    payload = _read_metadata(metadata_path)
    model_name = str(payload.get("name") or model_dir_name)
    model_path = model_root / "artifacts" / f"{model_dir_name}.keras"
    metrics = payload.get("metrics")
    labels = payload.get("labels")

    updated_at_candidates = [thread_root.stat().st_mtime, model_root.stat().st_mtime, metadata_path.stat().st_mtime]
    if model_path.exists():
        updated_at_candidates.append(model_path.stat().st_mtime)

    return (
        {
            "cnn_model_name": model_name,
            "cnn_model_storage_path": str(model_path),
            "cnn_model_download_path": str(model_path) if model_path.exists() else None,
            "cnn_model_artifact_path": model_path if model_path.exists() else None,
            "model_accuracy_scores": metrics if isinstance(metrics, dict) else {},
            "cnn_labels": labels if isinstance(labels, list) else [],
        },
        max(updated_at_candidates),
    )


def _build_saved_thread_summary(thread_root: Path) -> SavedThreadSummary:
    chat_payload, chat_updated_at, has_chat_state = _load_saved_chat(thread_root)
    dataset_payload, dataset_updated_at = _load_saved_dataset(thread_root)
    model_payload, model_updated_at = _load_saved_model(thread_root)
    updated_at = max(thread_root.stat().st_mtime, chat_updated_at, dataset_updated_at, model_updated_at)

    fallback_label = model_payload.get("cnn_model_name") or dataset_payload.get("dataset_name")
    fallback_preview = "Saved runtime artifacts available."
    if dataset_payload.get("dataset_name"):
        fallback_preview = f"Dataset: {dataset_payload['dataset_name']}"
    if model_payload.get("cnn_model_name"):
        model_preview = f"Model: {model_payload['cnn_model_name']}"
        fallback_preview = f"{fallback_preview} | {model_preview}" if fallback_preview else model_preview

    return SavedThreadSummary(
        thread_id=thread_root.name,
        updated_at=updated_at,
        has_chat_state=has_chat_state,
        label=chat_payload.get("label") or fallback_label,
        preview=chat_payload.get("preview") or fallback_preview,
        auto_label=bool(chat_payload.get("auto_label", True)),
        messages=chat_payload.get("messages") or [],
        dataset_name=dataset_payload.get("dataset_name"),
        dataset_storage_path=dataset_payload.get("dataset_storage_path"),
        dataset_download_path=dataset_payload.get("dataset_download_path"),
        dataset_archive_path=dataset_payload.get("dataset_archive_path"),
        cnn_model_name=model_payload.get("cnn_model_name"),
        cnn_model_storage_path=model_payload.get("cnn_model_storage_path"),
        cnn_model_download_path=model_payload.get("cnn_model_download_path"),
        cnn_model_artifact_path=model_payload.get("cnn_model_artifact_path"),
        model_accuracy_scores=model_payload.get("model_accuracy_scores") or {},
        cnn_labels=model_payload.get("cnn_labels") or [],
    )


def get_saved_thread(thread_id: str) -> SavedThreadSummary | None:
    thread_root = THREADS_DIR / sanitize_name(thread_id, "thread")
    if not thread_root.is_dir():
        return None
    return _build_saved_thread_summary(thread_root)


def list_saved_threads() -> list[SavedThreadSummary]:
    if not THREADS_DIR.exists():
        return []

    saved_threads: list[SavedThreadSummary] = []
    for thread_root in THREADS_DIR.iterdir():
        if not thread_root.is_dir():
            continue

        saved_threads.append(_build_saved_thread_summary(thread_root))

    return sorted(saved_threads, key=lambda item: item.updated_at, reverse=True)


def store_dataset_from_directory(source_dir: str | Path, thread_id: str, dataset_name: str, origin: str) -> StoredDataset:
    source_path = Path(source_dir)
    safe_dataset_name = sanitize_name(dataset_name, "dataset")
    dataset_root = get_thread_dataset_root(thread_id, safe_dataset_name)
    files_dir = dataset_root / "files"
    archive_dir = dataset_root / "archives"
    archive_path = archive_dir / f"{safe_dataset_name}.zip"

    _reset_directory(dataset_root)
    shutil.copytree(source_path, files_dir, dirs_exist_ok=True)
    archive_dir.mkdir(parents=True, exist_ok=True)
    zip_folder_to_file(files_dir, archive_path)
    _write_metadata(
        dataset_root / "metadata.json",
        {
            "thread_id": thread_id,
            "name": safe_dataset_name,
            "origin": origin,
            "files_dir": str(files_dir),
            "archive_path": str(archive_path),
        },
    )
    return StoredDataset(
        name=safe_dataset_name,
        thread_id=thread_id,
        root_dir=dataset_root,
        files_dir=files_dir,
        archive_path=archive_path,
        download_path=str(archive_path),
    )


def store_model_file(
    source_path: str | Path,
    thread_id: str,
    model_name: str,
    metrics: dict | None = None,
    labels: list[str] | None = None,
) -> StoredModel:
    source = Path(source_path)
    safe_model_name = sanitize_name(model_name, "model")
    model_root = get_thread_model_root(thread_id, safe_model_name)
    artifacts_dir = model_root / "artifacts"
    model_path = artifacts_dir / f"{safe_model_name}.keras"

    _reset_directory(model_root)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, model_path)
    _write_metadata(
        model_root / "metadata.json",
        {
            "thread_id": thread_id,
            "name": safe_model_name,
            "model_path": str(model_path),
            "metrics": metrics or {},
            "labels": labels or [],
        },
    )
    return StoredModel(
        name=safe_model_name,
        thread_id=thread_id,
        root_dir=model_root,
        model_path=model_path,
        download_path=str(model_path),
    )


def get_dataset_archive_path(thread_id: str, dataset_name: str) -> Path:
    safe_thread_id = sanitize_name(thread_id, "thread")
    safe_dataset_name = sanitize_name(dataset_name, "dataset")
    archive_path = THREADS_DIR / safe_thread_id / "datasets" / safe_dataset_name / "archives" / f"{safe_dataset_name}.zip"
    if not archive_path.exists():
        raise FileNotFoundError(f"Dataset archive not found for thread '{safe_thread_id}' and dataset '{safe_dataset_name}'.")
    return archive_path


def get_model_artifact_path(thread_id: str, model_name: str) -> Path:
    safe_thread_id = sanitize_name(thread_id, "thread")
    safe_model_name = sanitize_name(model_name, "model")
    model_path = THREADS_DIR / safe_thread_id / "models" / safe_model_name / "artifacts" / f"{safe_model_name}.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found for thread '{safe_thread_id}' and model '{safe_model_name}'.")
    return model_path
