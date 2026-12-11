"""Unit tests for hand segmentation."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.hand_segmentation import (
    HandSegmenter,
    SegmentationConfig,
    compute_padded_bbox,
    pad_to_square,
)


def _make_hand_frame(bg_bgr: tuple[int, int, int] = (30, 60, 30)) -> np.ndarray:
    frame = np.full((480, 640, 3), bg_bgr, dtype=np.uint8)
    hand = (140, 175, 225)
    cv2.circle(frame, (470, 270), 55, hand, -1)
    cv2.rectangle(frame, (445, 145), (465, 240), hand, -1)
    cv2.rectangle(frame, (480, 155), (500, 245), hand, -1)
    return frame


class TestHandSegmentation(unittest.TestCase):
    def test_padded_bbox_and_square_pad(self) -> None:
        _, _, w, h = compute_padded_bbox((420, 150, 80, 140), (480, 640))
        self.assertEqual(w, h)
        self.assertEqual(pad_to_square(np.zeros((60, 100, 3), dtype=np.uint8)).shape, (100, 100, 3))

    def test_strategies_detect_hand(self) -> None:
        frame = _make_hand_frame()
        for method in ("ycrcb", "hsv", "combined", "roi_box"):
            res = HandSegmenter(SegmentationConfig(method=method, min_contour_area=1500)).segment(frame)
            self.assertTrue(res.hand_detected)
            self.assertEqual(res.roi_image.shape[0], res.roi_image.shape[1])

    def test_bg_sub_detects_hand(self) -> None:
        bg = np.full((480, 640, 3), (40, 40, 40), dtype=np.uint8)
        seg = HandSegmenter(SegmentationConfig(method="bg_sub", min_contour_area=1500))
        for _ in range(10):
            seg.segment(bg)
        self.assertTrue(seg.segment(_make_hand_frame((40, 40, 40))).hand_detected)

    def test_no_hand_and_masked_roi(self) -> None:
        blank = np.full((480, 640, 3), (20, 40, 20), dtype=np.uint8)
        self.assertFalse(HandSegmenter().segment(blank).hand_detected)

        res = HandSegmenter(
            SegmentationConfig(method="ycrcb", apply_mask_to_roi=True, min_contour_area=1500)
        ).segment(_make_hand_frame())
        self.assertTrue(res.hand_detected)
        self.assertTrue(np.array_equal(res.roi_image[0, 0], np.zeros(3, dtype=np.uint8)))


if __name__ == "__main__":
    unittest.main()
