"""Unit tests for Phase 3 custom dataset collection."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.collect_data import (
    GESTURE_CLASSES,
    count_samples,
    ensure_dataset_dirs,
    extract_collection_roi,
    save_sample,
)
from src.hand_segmentation import HandSegmenter, SegmentationConfig


class TestCollectData(unittest.TestCase):
    def test_ensure_dirs_and_save_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dirs = ensure_dataset_dirs(root)
            self.assertEqual(set(dirs.keys()), set(GESTURE_CLASSES))
            self.assertTrue(all(p.is_dir() for p in dirs.values()))

            sample = np.zeros((128, 128, 3), dtype=np.uint8)
            saved = save_sample(sample, dirs["move"])
            self.assertTrue(saved.exists())

            counts = count_samples(root)
            self.assertEqual(counts["move"], 1)
            self.assertEqual(counts["no_hand"], 0)

    def test_extract_roi_for_hand_and_no_hand(self) -> None:
        blank = np.full((480, 640, 3), (20, 40, 20), dtype=np.uint8)
        seg = HandSegmenter(SegmentationConfig(method="ycrcb", min_contour_area=1500))

        no_hand_res = seg.segment(blank)
        self.assertIsNone(extract_collection_roi(blank, no_hand_res, "move", 128))
        no_hand_roi = extract_collection_roi(blank, no_hand_res, "no_hand", 128)
        self.assertIsNotNone(no_hand_roi)
        self.assertEqual(no_hand_roi.shape, (128, 128, 3))

        hand_frame = blank.copy()
        cv2.circle(hand_frame, (470, 270), 60, (140, 175, 225), -1)
        hand_res = seg.segment(hand_frame)
        move_roi = extract_collection_roi(hand_frame, hand_res, "move", 128)
        self.assertIsNotNone(move_roi)
        self.assertEqual(move_roi.shape, (128, 128, 3))


if __name__ == "__main__":
    unittest.main()
