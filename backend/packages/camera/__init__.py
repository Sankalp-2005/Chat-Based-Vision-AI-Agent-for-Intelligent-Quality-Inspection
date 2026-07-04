from collections.abc import Callable
from typing import Any


class AutoCaptureError(RuntimeError):
    """Raised when automatic camera capture could not complete."""


class AutoCaptureCancelledError(AutoCaptureError):
    """Raised when the user cancels the OpenCV capture window."""


AUTO_CAPTURE_IMPORT_ERROR: ModuleNotFoundError | None = None
AUTO_CAPTURE_AVAILABLE = False
_CAPTURE_IMPL: Callable[..., bytes] | None = None
_DETECT_IMPL: Callable[..., Any] | None = None
_ENCODE_IMPL: Callable[..., bytes] | None = None
_LIST_CAMERAS_IMPL: Callable[..., list[int]] | None = None
_RESOLVE_CAMERA_IMPL: Callable[..., int] | None = None
_ERROR_CLASS: type[RuntimeError] | None = None
_CANCELLED_ERROR_CLASS: type[RuntimeError] | None = None


def _load_auto_capture_impl() -> None:
    global AUTO_CAPTURE_AVAILABLE
    global AUTO_CAPTURE_IMPORT_ERROR
    global _CAPTURE_IMPL
    global _DETECT_IMPL
    global _ENCODE_IMPL
    global _LIST_CAMERAS_IMPL
    global _RESOLVE_CAMERA_IMPL
    global _ERROR_CLASS
    global _CANCELLED_ERROR_CLASS

    if (
        _CAPTURE_IMPL is not None
        and _DETECT_IMPL is not None
        and _ENCODE_IMPL is not None
        and _LIST_CAMERAS_IMPL is not None
        and _RESOLVE_CAMERA_IMPL is not None
        and _ERROR_CLASS is not None
        and _CANCELLED_ERROR_CLASS is not None
    ):
        AUTO_CAPTURE_AVAILABLE = True
        AUTO_CAPTURE_IMPORT_ERROR = None
        return

    try:
        from .auto_capture import (
            AutoCaptureCancelledError as cancelled_error_class,
            AutoCaptureError as error_class,
            capture_camera_frame_auto as capture_impl,
            detect_prominent_foreground_object as detect_impl,
            encode_frame_as_jpeg as encode_impl,
            list_available_camera_indices as list_cameras_impl,
            resolve_camera_index as resolve_camera_impl,
        )
    except ModuleNotFoundError as exc:
        AUTO_CAPTURE_AVAILABLE = False
        AUTO_CAPTURE_IMPORT_ERROR = exc
        return

    _CAPTURE_IMPL = capture_impl
    _DETECT_IMPL = detect_impl
    _ENCODE_IMPL = encode_impl
    _LIST_CAMERAS_IMPL = list_cameras_impl
    _RESOLVE_CAMERA_IMPL = resolve_camera_impl
    _ERROR_CLASS = error_class
    _CANCELLED_ERROR_CLASS = cancelled_error_class
    AUTO_CAPTURE_AVAILABLE = True
    AUTO_CAPTURE_IMPORT_ERROR = None


def is_auto_capture_available() -> bool:
    _load_auto_capture_impl()
    return AUTO_CAPTURE_AVAILABLE


def get_auto_capture_import_error() -> ModuleNotFoundError | None:
    _load_auto_capture_impl()
    return AUTO_CAPTURE_IMPORT_ERROR


def capture_camera_frame_auto(*args, **kwargs):
    _load_auto_capture_impl()
    if _CAPTURE_IMPL is None:
        raise AutoCaptureError(
            "Auto capture requires the optional 'opencv-python' package. "
            "Install it in the active environment to enable this feature."
        ) from AUTO_CAPTURE_IMPORT_ERROR
    try:
        return _CAPTURE_IMPL(*args, **kwargs)
    except Exception as exc:
        if _CANCELLED_ERROR_CLASS is not None and isinstance(exc, _CANCELLED_ERROR_CLASS):
            raise AutoCaptureCancelledError(str(exc)) from exc
        if _ERROR_CLASS is not None and isinstance(exc, _ERROR_CLASS):
            raise AutoCaptureError(str(exc)) from exc
        raise


def detect_prominent_foreground_object(*args, **kwargs):
    _load_auto_capture_impl()
    if _DETECT_IMPL is None:
        raise AutoCaptureError(
            "Auto capture is unavailable because OpenCV is not installed."
        ) from AUTO_CAPTURE_IMPORT_ERROR
    return _DETECT_IMPL(*args, **kwargs)


def encode_frame_as_jpeg(*args, **kwargs):
    _load_auto_capture_impl()
    if _ENCODE_IMPL is None:
        raise AutoCaptureError(
            "Auto capture is unavailable because OpenCV is not installed."
        ) from AUTO_CAPTURE_IMPORT_ERROR
    return _ENCODE_IMPL(*args, **kwargs)


def list_available_camera_indices(*args, **kwargs):
    _load_auto_capture_impl()
    if _LIST_CAMERAS_IMPL is None:
        raise AutoCaptureError(
            "Camera discovery is unavailable because OpenCV is not installed."
        ) from AUTO_CAPTURE_IMPORT_ERROR
    return _LIST_CAMERAS_IMPL(*args, **kwargs)


def resolve_camera_index(*args, **kwargs):
    _load_auto_capture_impl()
    if _RESOLVE_CAMERA_IMPL is None:
        raise AutoCaptureError(
            "Camera discovery is unavailable because OpenCV is not installed."
        ) from AUTO_CAPTURE_IMPORT_ERROR
    return _RESOLVE_CAMERA_IMPL(*args, **kwargs)


__all__ = [
    "AUTO_CAPTURE_AVAILABLE",
    "AUTO_CAPTURE_IMPORT_ERROR",
    "AutoCaptureCancelledError",
    "AutoCaptureError",
    "capture_camera_frame_auto",
    "detect_prominent_foreground_object",
    "encode_frame_as_jpeg",
    "get_auto_capture_import_error",
    "is_auto_capture_available",
    "list_available_camera_indices",
    "resolve_camera_index",
]
