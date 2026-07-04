from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.packages.audio.transcription import AudioTranscriptionError, transcribe_audio_bytes
from backend.packages.camera import (
    AutoCaptureCancelledError,
    AutoCaptureError,
    capture_camera_frame_auto,
    get_auto_capture_import_error,
    is_auto_capture_available,
    list_available_camera_indices,
    resolve_camera_index,
)
from backend.packages.storage.local_store import list_saved_threads, save_thread_state
from backend.services.workflow_service import UploadItem, WorkflowInputError, WorkflowResult, run_workflow_request

PROJECT_TITLE = "Chat-Based Vision AI Agent for Intelligent Quality Inspection"
PROJECT_SHORT_NAME = "Vision AI Agent"

st.set_page_config(page_title=PROJECT_TITLE, layout="wide", initial_sidebar_state="expanded")


def render_global_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --app-bg: #101113;
            --sidebar-bg: #15171a;
            --surface: #1b1d21;
            --surface-hover: #22252a;
            --border: #2e3238;
            --text: #f1f3f5;
            --muted: #a4a9b2;
            --accent: #6d8cff;
            --accent-hover: #829cff;
        }

        .stApp {
            background: var(--app-bg);
            color: var(--text);
        }

        .block-container {
            max-width: 980px;
            padding-top: 2rem;
            padding-bottom: 7rem;
        }

        [data-testid="stSidebar"] {
            background: var(--sidebar-bg);
            border-right: 1px solid var(--border);
        }

        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.45rem;
        }

        h1, h2, h3 {
            letter-spacing: 0;
            color: var(--text);
        }

        h1 {
            font-size: 1.85rem;
            margin-bottom: 0.2rem;
        }

        div[data-testid="stCaptionContainer"] {
            color: var(--muted);
        }

        .section-label {
            color: var(--muted);
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin: 0.65rem 0 0.2rem;
        }

        [data-testid="stButton"] > button,
        [data-testid="stDownloadButton"] > button {
            border-radius: 6px;
            border-color: var(--border);
            background: var(--surface);
            color: var(--text);
        }

        [data-testid="stButton"] > button[kind="primary"] {
            background: var(--accent);
            border-color: var(--accent);
            color: #0b1020;
        }

        [data-testid="stButton"] > button[kind="primary"]:hover {
            background: var(--accent-hover);
            border-color: var(--accent-hover);
        }

        [data-testid="stChatMessage"] {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 0.8rem 0.9rem;
            margin-bottom: 0.55rem;
            box-shadow: none;
        }

        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] li {
            color: var(--text);
            overflow-wrap: anywhere;
            word-break: normal;
        }

        [data-testid="stChatInput"] {
            background: rgba(16, 17, 19, 0.96);
            border-top: 1px solid var(--border);
            padding-top: 0.7rem;
        }

        [data-testid="stChatInput"] textarea,
        [data-testid="stChatInput"] div[data-baseweb="textarea"] {
            background: var(--surface);
            color: var(--text);
        }

        [data-testid="stChatInput"] button {
            background: var(--accent);
            color: #0b1020;
            border-radius: 6px;
        }

        [data-testid="stFileUploader"] {
            background: var(--surface);
            border-radius: 6px;
        }

        .st-key-input_panel button {
            background: var(--surface);
            color: var(--text);
            border: 1px solid var(--border);
            border-radius: 6px;
            font-weight: 500;
        }

        .st-key-input_panel button:hover {
            background: var(--surface-hover);
            border-color: var(--accent);
        }

        [data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 0.55rem 0.65rem;
        }

        hr {
            border-color: var(--border);
            margin: 0.45rem 0 0.65rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_section_label(label: str) -> None:
    st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)


def _default_thread_label(index: int) -> str:
    return f"Thread {index}"


def _humanize_thread_name(name: str | None) -> str:
    if not name:
        return ""
    return " ".join(name.replace("-", " ").replace("_", " ").split()).strip()


def _format_score(value) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.2f}"
    return "-"


def _saved_thread_artifacts(thread) -> dict:
    return {
        "dataset_name": thread.dataset_name,
        "dataset_storage_path": thread.dataset_storage_path,
        "dataset_download_path": thread.dataset_download_path,
        "dataset_archive_path": str(thread.dataset_archive_path) if thread.dataset_archive_path else None,
        "cnn_model_name": thread.cnn_model_name,
        "cnn_model_storage_path": thread.cnn_model_storage_path,
        "cnn_model_download_path": thread.cnn_model_download_path,
        "cnn_model_artifact_path": str(thread.cnn_model_artifact_path) if thread.cnn_model_artifact_path else None,
        "model_accuracy_scores": thread.model_accuracy_scores or {},
        "cnn_labels": thread.cnn_labels or [],
    }


def persist_thread(thread_id: str) -> None:
    thread = st.session_state.threads.get(thread_id)
    if not thread:
        return

    save_thread_state(
        thread_id,
        label=thread["label"],
        preview=thread["preview"],
        messages=thread["messages"],
        updated_at=thread["updated_at"],
        auto_label=thread.get("auto_label", True),
    )


def bootstrap_threads_from_runtime() -> None:
    restored_thread_ids = []

    for index, saved_thread in enumerate(list_saved_threads(), start=1):
        if not saved_thread.has_chat_state:
            continue

        existing_thread = st.session_state.threads.get(saved_thread.thread_id, {})
        restored_messages = [
            {
                "role": message.role,
                "text": message.text,
                "image_bytes": message.image_bytes,
                "caption": message.caption,
            }
            for message in saved_thread.messages
        ]
        preview = (saved_thread.preview or existing_thread.get("preview") or "No messages yet.")[:72]
        label = (
            saved_thread.label
            or existing_thread.get("label")
            or _default_thread_label(index)
        )[:40]

        st.session_state.threads[saved_thread.thread_id] = {
            "label": label,
            "preview": preview,
            "messages": restored_messages or existing_thread.get("messages", []),
            "artifacts": _saved_thread_artifacts(saved_thread),
            "updated_at": saved_thread.updated_at,
            "auto_label": saved_thread.auto_label if restored_messages else existing_thread.get("auto_label", True),
        }
        restored_thread_ids.append(saved_thread.thread_id)

    if restored_thread_ids:
        remaining_thread_ids = [
            thread_id
            for thread_id in st.session_state.thread_order
            if thread_id not in restored_thread_ids and thread_id in st.session_state.threads
        ]
        st.session_state.thread_order = restored_thread_ids + remaining_thread_ids
        if st.session_state.active_thread_id not in st.session_state.threads:
            st.session_state.active_thread_id = restored_thread_ids[0]

    st.session_state.next_thread_number = max(st.session_state.next_thread_number, len(st.session_state.threads) + 1)


def ensure_session_state() -> None:
    if "widget_nonce" not in st.session_state:
        st.session_state.widget_nonce = 0
    if "next_thread_number" not in st.session_state:
        st.session_state.next_thread_number = 1
    if "threads" not in st.session_state:
        st.session_state.threads = {}
    if "thread_order" not in st.session_state:
        st.session_state.thread_order = []
    if "active_thread_id" not in st.session_state:
        st.session_state.active_thread_id = None
    if "runtime_bootstrapped" not in st.session_state:
        st.session_state.runtime_bootstrapped = False

    if not st.session_state.runtime_bootstrapped:
        bootstrap_threads_from_runtime()
        st.session_state.runtime_bootstrapped = True

    if not st.session_state.threads:
        create_new_thread()
    elif st.session_state.active_thread_id not in st.session_state.threads:
        st.session_state.active_thread_id = st.session_state.thread_order[0]


def create_new_thread() -> str:
    thread_id = str(uuid.uuid4())
    thread_index = st.session_state.next_thread_number
    st.session_state.next_thread_number += 1
    st.session_state.threads[thread_id] = {
        "label": _default_thread_label(thread_index),
        "preview": "No messages yet.",
        "messages": [],
        "artifacts": {},
        "updated_at": time.time(),
        "auto_label": True,
    }
    st.session_state.thread_order = [thread_id, *[item for item in st.session_state.thread_order if item != thread_id]]
    st.session_state.active_thread_id = thread_id
    st.session_state.widget_nonce += 1
    persist_thread(thread_id)
    return thread_id


def get_active_thread_id() -> str:
    return st.session_state.active_thread_id


def get_active_thread() -> dict:
    return st.session_state.threads[get_active_thread_id()]


def touch_thread(thread_id: str) -> None:
    if thread_id not in st.session_state.threads:
        return
    st.session_state.threads[thread_id]["updated_at"] = time.time()
    st.session_state.thread_order = [thread_id, *[item for item in st.session_state.thread_order if item != thread_id]]


def set_active_thread(thread_id: str) -> None:
    if thread_id in st.session_state.threads:
        st.session_state.active_thread_id = thread_id


def reset_input_widgets() -> None:
    st.session_state.widget_nonce += 1


def update_thread_preview(thread_id: str, user_text: str) -> None:
    preview = " ".join(user_text.strip().split())
    if not preview:
        return
    preview = preview[:72]
    thread = st.session_state.threads[thread_id]
    thread["preview"] = preview
    if thread.get("auto_label", False):
        thread["label"] = preview[:40]


def store_artifacts(result: WorkflowResult) -> None:
    get_active_thread()["artifacts"] = {
        "dataset_name": result.dataset_name,
        "dataset_storage_path": result.dataset_storage_path,
        "dataset_download_path": result.dataset_download_path,
        "dataset_archive_path": str(result.dataset_archive_path) if result.dataset_archive_path else None,
        "cnn_model_name": result.cnn_model_name,
        "cnn_model_storage_path": result.cnn_model_storage_path,
        "cnn_model_download_path": result.cnn_model_download_path,
        "cnn_model_artifact_path": str(result.cnn_model_artifact_path) if result.cnn_model_artifact_path else None,
        "model_accuracy_scores": result.model_accuracy_scores or {},
        "cnn_labels": result.cnn_labels,
    }
    persist_thread(get_active_thread_id())


def append_chat_message(role: str, text: str | None = None, image_bytes: bytes | None = None, caption: str | None = None) -> None:
    thread_id = get_active_thread_id()
    thread = st.session_state.threads[thread_id]
    thread["messages"].append(
        {
            "role": role,
            "text": text,
            "image_bytes": image_bytes,
            "caption": caption,
        }
    )
    if role == "user" and text:
        update_thread_preview(thread_id, text)
    touch_thread(thread_id)
    persist_thread(thread_id)


def handle_request(
    *,
    user_text: str,
    message: str | None = None,
    image_bytes: bytes | None = None,
    image_source: str | None = None,
    image_caption: str | None = None,
    upload_items: list[UploadItem] | None = None,
) -> None:
    append_chat_message("user", text=user_text, image_bytes=image_bytes, caption=image_caption)

    try:
        with st.spinner("Running the workflow..."):
            result = run_workflow_request(
                thread_id=get_active_thread_id(),
                message=message,
                image_bytes=image_bytes,
                image_source=image_source,
                upload_items=upload_items,
            )
    except WorkflowInputError as exc:
        append_chat_message("assistant", text=f"Request failed: {exc}")
        return
    except Exception as exc:
        append_chat_message("assistant", text=f"Request failed: {exc}")
        return

    st.session_state.active_thread_id = result.thread_id
    store_artifacts(result)
    append_chat_message("assistant", text=result.response)


def uploaded_file_to_item(uploaded_file) -> UploadItem:
    return UploadItem(
        filename=uploaded_file.name,
        content=uploaded_file.getvalue(),
        relative_path=uploaded_file.name,
    )


def render_thread_list() -> None:
    with st.sidebar:
        st.title(PROJECT_SHORT_NAME)
        render_section_label("Threads")
        if st.button("New Thread", type="primary", use_container_width=True):
            create_new_thread()
            st.rerun()

        active_thread_id = get_active_thread_id()
        for thread_id in st.session_state.thread_order:
            thread = st.session_state.threads[thread_id]
            button_type = "primary" if thread_id == active_thread_id else "secondary"
            if st.button(thread["label"], key=f"thread-{thread_id}", type=button_type, use_container_width=True):
                set_active_thread(thread_id)
                st.rerun()
            st.caption(thread["preview"])
            st.divider()


def render_artifacts() -> None:
    artifacts = get_active_thread().get("artifacts", {})

    with st.sidebar:
        render_section_label("Current Thread")
        st.caption(get_active_thread_id())

        render_section_label("Artifacts")
        has_artifacts = False
        dataset_archive_path = artifacts.get("dataset_archive_path")
        if dataset_archive_path:
            dataset_archive = Path(dataset_archive_path)
            if dataset_archive.exists():
                has_artifacts = True
                st.caption(f"Dataset: {artifacts.get('dataset_name')}")
                st.download_button(
                    "Download Dataset Zip",
                    data=dataset_archive.read_bytes(),
                    file_name=dataset_archive.name,
                    mime="application/zip",
                    use_container_width=True,
                )

        model_artifact_path = artifacts.get("cnn_model_artifact_path")
        if model_artifact_path:
            model_artifact = Path(model_artifact_path)
            if model_artifact.exists():
                has_artifacts = True
                st.caption(f"Model: {artifacts.get('cnn_model_name')}")
                st.download_button(
                    "Download Model",
                    data=model_artifact.read_bytes(),
                    file_name=model_artifact.name,
                    mime="application/octet-stream",
                    use_container_width=True,
                )

        metrics = artifacts.get("model_accuracy_scores") or {}
        if metrics:
            has_artifacts = True
            metric_columns = st.columns(3)
            metric_columns[0].metric("Train", _format_score(metrics.get("train_accuracy")))
            metric_columns[1].metric("Valid", _format_score(metrics.get("validation_accuracy")))
            metric_columns[2].metric("Test", _format_score(metrics.get("test_accuracy")))

        labels = artifacts.get("cnn_labels") or []
        if labels:
            has_artifacts = True
            st.caption("Model labels")
            st.write(", ".join(labels))

        if not has_artifacts:
            st.caption("No artifacts yet.")


def render_chat() -> None:
    active_thread = get_active_thread()
    st.title(PROJECT_TITLE)
    st.caption(f"{active_thread['label']} · {get_active_thread_id()[:8]}")

    if not active_thread["messages"]:
        st.info("Start with a message, upload a dataset, or send an image for inference.")

    for message in active_thread["messages"]:
        with st.chat_message(message["role"]):
            if message.get("text"):
                st.markdown(message["text"])
            if message.get("image_bytes"):
                _, image_col, _ = st.columns([1, 1.6, 1])
                with image_col:
                    st.image(
                        message["image_bytes"],
                        caption=message.get("caption") or "Attached image",
                        width=320,
                    )

    render_chat_actions()


def render_chat_actions() -> None:
    nonce = st.session_state.widget_nonce
    with st.container(key="input_panel"):
        action_cols = st.columns(4)

        with action_cols[0]:
            with st.popover(":material/image: Image", help="Upload an inference image", use_container_width=True):
                uploaded_image = st.file_uploader(
                    "Select image",
                    type=["png", "jpg", "jpeg", "webp"],
                    key=f"image-upload-{nonce}",
                )
                if st.button("Send image", key=f"image-send-{nonce}", use_container_width=True):
                    if uploaded_image is None:
                        st.warning("Select an image first.")
                    else:
                        image_bytes = uploaded_image.getvalue()
                        handle_request(
                            user_text=f"Image sent for inference: {uploaded_image.name}",
                            image_bytes=image_bytes,
                            image_source="uploaded_image",
                            image_caption=uploaded_image.name,
                        )
                        reset_input_widgets()
                        st.rerun()

        with action_cols[1]:
            with st.popover(":material/folder_open: Dataset", help="Upload a dataset folder or files", use_container_width=True):
                dataset_note = st.text_input(
                    "Optional message",
                    value="I uploaded a dataset folder. Please continue with the CNN workflow.",
                    key=f"dataset-note-{nonce}",
                )
                dataset_files = st.file_uploader(
                    "Upload a dataset folder",
                    accept_multiple_files="directory",
                    key=f"dataset-directory-{nonce}",
                )
                support_files = st.file_uploader(
                    "Or upload multiple files",
                    accept_multiple_files=True,
                    key=f"dataset-files-{nonce}",
                )
                if st.button("Send files", key=f"dataset-send-{nonce}", use_container_width=True):
                    selected_files = list(dataset_files or []) + list(support_files or [])
                    if not selected_files:
                        st.warning("Select a folder or some files first.")
                    else:
                        upload_items = [uploaded_file_to_item(uploaded_file) for uploaded_file in selected_files]
                        handle_request(
                            user_text=f"Uploaded {len(upload_items)} file(s) for the workflow.",
                            message=dataset_note,
                            upload_items=upload_items,
                        )
                        reset_input_widgets()
                        st.rerun()

        with action_cols[2]:
            with st.popover(":material/photo_camera: Camera", help="Capture an image from the camera", use_container_width=True):
                auto_capture_available = is_auto_capture_available()
                auto_capture_import_error = get_auto_capture_import_error()
                available_camera_indices: list[int] = []
                preferred_camera_index: int | None = None

                if auto_capture_available:
                    try:
                        available_camera_indices = list_available_camera_indices()
                        preferred_camera_index = resolve_camera_index()
                    except AutoCaptureError:
                        available_camera_indices = []
                        preferred_camera_index = None

                if available_camera_indices:
                    st.caption(
                        f"Detected cameras: {', '.join(str(index) for index in available_camera_indices)}. "
                        f"Auto capture will prefer camera {preferred_camera_index}."
                    )
                if not auto_capture_available:
                    st.info("Auto capture is unavailable in this environment until `opencv-python` is installed.")
                    st.caption(f"Active Python: {sys.executable}")
                    if auto_capture_import_error is not None:
                        st.caption(f"Import error: {auto_capture_import_error}")
                if st.button("Start auto capture", key=f"camera-auto-send-{nonce}", use_container_width=True):
                    try:
                        image_bytes = capture_camera_frame_auto()
                    except AutoCaptureCancelledError as exc:
                        st.info(str(exc))
                    except AutoCaptureError as exc:
                        st.warning(f"Auto capture failed: {exc}")
                    else:
                        handle_request(
                            user_text="Auto-captured camera image sent for inference.",
                            image_bytes=image_bytes,
                            image_source="live_camera",
                            image_caption="Auto capture",
                        )
                        reset_input_widgets()
                        st.rerun()

                st.divider()
                camera_image = st.camera_input("Capture image", key=f"camera-input-{nonce}")
                if st.button("Send capture", key=f"camera-send-{nonce}", use_container_width=True):
                    if camera_image is None:
                        st.warning("Capture an image first.")
                    else:
                        image_bytes = camera_image.getvalue()
                        handle_request(
                            user_text="Camera image sent for inference.",
                            image_bytes=image_bytes,
                            image_source="camera_capture",
                            image_caption="Camera capture",
                        )
                        reset_input_widgets()
                        st.rerun()

        with action_cols[3]:
            with st.popover(":material/mic: Audio", help="Record an audio prompt", use_container_width=True):
                audio_language = st.text_input("Language code", value="en", key=f"audio-language-{nonce}")
                audio_clip = st.audio_input("Record audio", key=f"audio-input-{nonce}")
                if st.button("Transcribe and send", key=f"audio-send-{nonce}", use_container_width=True):
                    if audio_clip is None:
                        st.warning("Record an audio prompt first.")
                    else:
                        try:
                            transcript = transcribe_audio_bytes(
                                audio_clip.getvalue(),
                                filename=audio_clip.name or "voice-prompt.wav",
                                language=audio_language or "en",
                            )
                        except AudioTranscriptionError as exc:
                            append_chat_message("assistant", text=f"Audio transcription failed: {exc}")
                        except Exception as exc:
                            append_chat_message("assistant", text=f"Audio transcription failed: {exc}")
                        else:
                            handle_request(
                                user_text=f"Audio prompt transcript:\n{transcript}",
                                message=transcript,
                            )
                        reset_input_widgets()
                        st.rerun()


def main() -> None:
    render_global_styles()
    ensure_session_state()
    render_thread_list()
    render_artifacts()
    render_chat()

    prompt = st.chat_input("Type a message for the workflow")
    if prompt:
        handle_request(user_text=prompt, message=prompt)
        st.rerun()


if __name__ == "__main__":
    main()
