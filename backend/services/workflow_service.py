from __future__ import annotations

import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from backend.packages.main_graph import main_graph
from backend.packages.state.checkpoint import checkpointer
from backend.packages.storage.local_store import (
    UPLOADS_DIR,
    get_saved_thread,
    get_dataset_archive_path,
    get_model_artifact_path,
    store_dataset_from_directory,
)

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


class WorkflowInputError(ValueError):
    """Raised when the user request is missing required workflow inputs."""


@dataclass(frozen=True)
class UploadItem:
    filename: str
    content: bytes
    relative_path: str | None = None


@dataclass(frozen=True)
class WorkflowResult:
    thread_id: str
    response: str
    dataset_name: str | None = None
    dataset_storage_path: str | None = None
    dataset_download_path: str | None = None
    dataset_archive_path: Path | None = None
    cnn_model_name: str | None = None
    cnn_model_storage_path: str | None = None
    cnn_model_download_path: str | None = None
    cnn_model_artifact_path: Path | None = None
    model_accuracy_scores: dict[str, Any] | None = None
    cnn_labels: list[str] = field(default_factory=list)


def _clean_message(message: str | None) -> str | None:
    if message is None:
        return None
    stripped = message.strip()
    return stripped or None


def _sanitize_upload_path(raw_name: str | None) -> list[str]:
    if not raw_name:
        return []
    candidate_path = Path(raw_name.replace("\\", "/"))
    return [part for part in candidate_path.parts if part not in {"", ".", ".."}]


def _persist_upload_items(upload_items: list[UploadItem]) -> tuple[Path, Path, str]:
    temp_root = UPLOADS_DIR / f"upload-{uuid.uuid4().hex}"
    temp_root.mkdir(parents=True, exist_ok=False)
    relative_parts_list: list[list[str]] = []

    for item in upload_items:
        relative_parts = _sanitize_upload_path(item.relative_path or item.filename)
        if not relative_parts:
            continue

        relative_parts_list.append(relative_parts)
        destination = temp_root.joinpath(*relative_parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(item.content)

    if not relative_parts_list:
        raise WorkflowInputError("No valid files were uploaded.")

    top_level_parts = {parts[0] for parts in relative_parts_list}
    has_wrapped_root = len(top_level_parts) == 1 and any(len(parts) > 1 for parts in relative_parts_list)

    if has_wrapped_root:
        dataset_name = next(iter(top_level_parts))
        dataset_root = temp_root / dataset_name
    else:
        dataset_name = "user_dataset"
        dataset_root = temp_root

    return temp_root, dataset_root, dataset_name


def _graph_state_to_dict(graph_state: Any) -> dict[str, Any]:
    if isinstance(graph_state, dict):
        return graph_state
    if hasattr(graph_state, "model_dump"):
        return graph_state.model_dump()
    return dict(graph_state)


def _restore_saved_thread_state(thread_id: str, config: dict[str, dict[str, str]]) -> dict[str, Any]:
    saved_thread = get_saved_thread(thread_id)
    if saved_thread is None:
        return {}

    restored_state: dict[str, Any] = {}
    if saved_thread.dataset_storage_path and Path(saved_thread.dataset_storage_path).exists():
        restored_state.update(
            {
                "dataset_name": saved_thread.dataset_name,
                "dataset_storage_path": saved_thread.dataset_storage_path,
                "dataset_download_path": saved_thread.dataset_download_path,
                "temp_dataset_path": saved_thread.dataset_storage_path,
            }
        )

    if saved_thread.cnn_model_artifact_path and saved_thread.cnn_model_artifact_path.exists():
        model_path = str(saved_thread.cnn_model_artifact_path)
        restored_state.update(
            {
                "cnn_model_name": saved_thread.cnn_model_name,
                "cnn_model_storage_path": model_path,
                "cnn_model_download_path": saved_thread.cnn_model_download_path,
                "temp_model_path": model_path,
                "model_accuracy_scores": saved_thread.model_accuracy_scores or {},
                "cnn_labels": saved_thread.cnn_labels,
            }
        )

    if checkpointer.get(config) is None:
        history = []
        for message in saved_thread.messages:
            if not message.text:
                continue
            if message.role == "user":
                history.append(HumanMessage(content=message.text))
            elif message.role == "assistant":
                history.append(AIMessage(content=message.text))
        if history:
            restored_state["history"] = history

    return restored_state


def _build_result(thread_id: str, graph_state: Any) -> WorkflowResult:
    state = _graph_state_to_dict(graph_state)
    dataset_name = state.get("dataset_name")
    cnn_model_name = state.get("cnn_model_name")

    dataset_archive_path = None
    if dataset_name:
        try:
            dataset_archive_path = get_dataset_archive_path(thread_id, dataset_name)
        except FileNotFoundError:
            dataset_archive_path = None

    cnn_model_artifact_path = None
    if cnn_model_name:
        try:
            cnn_model_artifact_path = get_model_artifact_path(thread_id, cnn_model_name)
        except FileNotFoundError:
            cnn_model_artifact_path = None

    return WorkflowResult(
        thread_id=thread_id,
        response=state.get("current_output") or "",
        dataset_name=dataset_name,
        dataset_storage_path=state.get("dataset_storage_path"),
        dataset_download_path=state.get("dataset_download_path"),
        dataset_archive_path=dataset_archive_path,
        cnn_model_name=cnn_model_name,
        cnn_model_storage_path=state.get("cnn_model_storage_path"),
        cnn_model_download_path=state.get("cnn_model_download_path"),
        cnn_model_artifact_path=cnn_model_artifact_path,
        model_accuracy_scores=state.get("model_accuracy_scores"),
        cnn_labels=state.get("cnn_labels") or [],
    )


def run_workflow_request(
    *,
    thread_id: str | None,
    message: str | None = None,
    image_bytes: bytes | None = None,
    image_source: str | None = None,
    upload_items: list[UploadItem] | None = None,
) -> WorkflowResult:
    current_thread_id = thread_id or str(uuid.uuid4())
    cleaned_message = _clean_message(message)
    upload_items = [item for item in upload_items or [] if item.filename]

    if image_bytes is not None and upload_items:
        raise WorkflowInputError("Choose either an image or files/folder upload for a single request.")

    if cleaned_message is None and image_bytes is None and not upload_items:
        raise WorkflowInputError("Send a message, an image, or a file/folder upload.")

    config = {"configurable": {"thread_id": current_thread_id}}
    graph_input: dict[str, str | bytes] = {"thread_id": current_thread_id}
    graph_input.update(_restore_saved_thread_state(current_thread_id, config))

    if upload_items:
        temp_root, dataset_root, dataset_name = _persist_upload_items(upload_items)
        try:
            stored_dataset = store_dataset_from_directory(
                dataset_root,
                thread_id=current_thread_id,
                dataset_name=dataset_name,
                origin="uploaded",
            )
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)

        graph_input.update(
            {
                "current_input": cleaned_message or "I uploaded a dataset folder. Please continue with the CNN workflow.",
                "temp_dataset_path": str(stored_dataset.files_dir),
                "dataset_name": stored_dataset.name,
                "dataset_storage_path": str(stored_dataset.files_dir),
                "dataset_download_path": stored_dataset.download_path,
            }
        )
    elif image_bytes is not None:
        graph_input["current_input"] = image_bytes
        graph_input["image_source"] = image_source or "uploaded_image"
    else:
        graph_input["current_input"] = cleaned_message or ""

    graph_state = main_graph.invoke(graph_input, config=config)
    return _build_result(current_thread_id, graph_state)
