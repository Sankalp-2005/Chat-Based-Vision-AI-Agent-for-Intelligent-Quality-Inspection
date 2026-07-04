import platform
import platform
import time

import cv2
import numpy as np


class AutoCaptureError(RuntimeError):
    """Raised when automatic camera capture could not complete."""


class AutoCaptureCancelledError(AutoCaptureError):
    """Raised when the user cancels the OpenCV capture window."""


def detect_prominent_foreground_object(
    foreground_mask: np.ndarray,
    *,
    min_area_ratio: float = 0.08,
) -> tuple[bool, tuple[int, int, int, int] | None, float]:
    """Return whether the mask contains a foreground region large enough to count as an object."""
    frame_area = float(foreground_mask.shape[0] * foreground_mask.shape[1])
    contours, _ = cv2.findContours(foreground_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    largest_bbox: tuple[int, int, int, int] | None = None
    largest_ratio = 0.0

    for contour in contours:
        contour_area = float(cv2.contourArea(contour))
        if contour_area <= 0:
            continue

        area_ratio = contour_area / frame_area
        if area_ratio > largest_ratio:
            largest_ratio = area_ratio
            largest_bbox = cv2.boundingRect(contour)

    if largest_ratio < min_area_ratio:
        return False, None, largest_ratio

    return True, largest_bbox, largest_ratio


def encode_frame_as_jpeg(frame: np.ndarray) -> bytes:
    ok, encoded_frame = cv2.imencode(".jpg", frame)
    if not ok:
        raise AutoCaptureError("OpenCV could not encode the captured frame.")
    return encoded_frame.tobytes()


def _camera_backends() -> list[int | None]:
    backends: list[int | None] = [None]
    if platform.system().lower() == "windows":
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, None]
    return backends


def list_available_camera_indices(*, max_indices: int = 5) -> list[int]:
    available_indices: list[int] = []

    for camera_index in range(max_indices):
        for backend in _camera_backends():
            capture = cv2.VideoCapture(camera_index) if backend is None else cv2.VideoCapture(camera_index, backend)
            try:
                if capture.isOpened():
                    ok, _ = capture.read()
                    if ok:
                        available_indices.append(camera_index)
                        break
            finally:
                capture.release()

    return available_indices


def resolve_camera_index(camera_index: int | None = None, *, max_indices: int = 5) -> int:
    if camera_index is not None:
        return camera_index

    available_indices = list_available_camera_indices(max_indices=max_indices)
    if not available_indices:
        raise AutoCaptureError("Could not find any available camera devices.")

    # Prefer an external/secondary camera such as a phone webcam when present.
    for preferred_index in available_indices:
        if preferred_index != 0:
            return preferred_index

    return available_indices[0]


def _open_video_capture(camera_index: int) -> cv2.VideoCapture:
    backends = _camera_backends()

    for backend in backends:
        capture = cv2.VideoCapture(camera_index) if backend is None else cv2.VideoCapture(camera_index, backend)
        if capture.isOpened():
            return capture
        capture.release()

    raise AutoCaptureError("Could not access the webcam. Check that no other app is using it.")


def capture_camera_frame_auto(
    *,
    camera_index: int | None = None,
    max_camera_index: int = 5,
    timeout_seconds: float = 12.0,
    min_area_ratio: float = 0.08,
    warmup_frames: int = 20,
    required_stable_frames: int = 8,
) -> bytes:
    """
    Open a webcam preview and automatically capture a frame once a foreground object
    remains in view for several consecutive frames.
    """
    selected_camera_index = resolve_camera_index(camera_index, max_indices=max_camera_index)
    capture = _open_video_capture(selected_camera_index)
    window_name = f"OpenCV Auto Capture - Camera {selected_camera_index}"
    subtractor = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=50, detectShadows=True)
    kernel = np.ones((5, 5), dtype=np.uint8)
    stable_detections = 0
    frame_count = 0
    start_time = time.monotonic()

    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 960, 720)

        while time.monotonic() - start_time <= timeout_seconds:
            ok, frame = capture.read()
            if not ok:
                continue

            frame = cv2.flip(frame, 1)
            frame_count += 1

            foreground_mask = subtractor.apply(frame)
            foreground_mask = cv2.GaussianBlur(foreground_mask, (5, 5), 0)
            _, foreground_mask = cv2.threshold(foreground_mask, 200, 255, cv2.THRESH_BINARY)
            foreground_mask = cv2.morphologyEx(foreground_mask, cv2.MORPH_OPEN, kernel)
            foreground_mask = cv2.dilate(foreground_mask, kernel, iterations=2)

            has_object, bbox, area_ratio = detect_prominent_foreground_object(
                foreground_mask,
                min_area_ratio=min_area_ratio,
            )

            if frame_count <= warmup_frames:
                stable_detections = 0
                status_text = "Stabilizing camera..."
                status_color = (0, 165, 255)
            elif has_object:
                stable_detections += 1
                status_text = f"Object detected ({stable_detections}/{required_stable_frames})"
                status_color = (0, 200, 0)
            else:
                stable_detections = 0
                status_text = "Show the object in front of the camera"
                status_color = (0, 0, 255)

            display_frame = frame.copy()
            if bbox is not None:
                x, y, width, height = bbox
                cv2.rectangle(display_frame, (x, y), (x + width, y + height), status_color, 2)
                cv2.putText(
                    display_frame,
                    f"Area: {area_ratio * 100:.1f}%",
                    (x, max(30, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    status_color,
                    2,
                    cv2.LINE_AA,
                )

            seconds_left = max(0.0, timeout_seconds - (time.monotonic() - start_time))
            cv2.putText(
                display_frame,
                status_text,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                status_color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display_frame,
                f"Camera {selected_camera_index} | {seconds_left:.0f}s left | Press Q or Esc to cancel",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                raise AutoCaptureCancelledError("Auto capture was cancelled.")

            if stable_detections >= required_stable_frames:
                return encode_frame_as_jpeg(frame)
    except cv2.error as exc:
        raise AutoCaptureError(
            "OpenCV could not open the live preview window for auto capture."
        ) from exc
    finally:
        capture.release()
        try:
            cv2.destroyWindow(window_name)
        except cv2.error:
            cv2.destroyAllWindows()

    raise AutoCaptureError("No object was detected before the auto-capture timeout.")
