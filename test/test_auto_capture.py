import unittest

import cv2
import numpy as np

from backend.packages.camera.auto_capture import detect_prominent_foreground_object, encode_frame_as_jpeg


class AutoCaptureTests(unittest.TestCase):
    def test_detect_prominent_foreground_object_accepts_large_foreground_region(self) -> None:
        foreground_mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(foreground_mask, (10, 10), (50, 50), 255, -1)

        detected, bbox, area_ratio = detect_prominent_foreground_object(foreground_mask, min_area_ratio=0.08)

        self.assertTrue(detected)
        self.assertIsNotNone(bbox)
        self.assertGreaterEqual(area_ratio, 0.08)

    def test_detect_prominent_foreground_object_rejects_small_foreground_region(self) -> None:
        foreground_mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(foreground_mask, (10, 10), (25, 25), 255, -1)

        detected, bbox, area_ratio = detect_prominent_foreground_object(foreground_mask, min_area_ratio=0.08)

        self.assertFalse(detected)
        self.assertIsNone(bbox)
        self.assertLess(area_ratio, 0.08)

    def test_encode_frame_as_jpeg_returns_binary_image_bytes(self) -> None:
        frame = np.full((24, 24, 3), 140, dtype=np.uint8)

        encoded = encode_frame_as_jpeg(frame)

        self.assertIsInstance(encoded, bytes)
        self.assertGreater(len(encoded), 0)


if __name__ == "__main__":
    unittest.main()
