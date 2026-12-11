"""Unit tests for preprocessing, splitting, and augmentation."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.collect_data import GESTURE_CLASSES
from src.preprocessing import (
    build_augmentation_layer,
    build_tf_dataset,
    compute_class_weights,
    load_dataset_arrays,
    preprocess_roi,
    split_custom_dataset,
)


class TestPreprocessing(unittest.TestCase):
    def test_preprocess_roi_rgb_and_range(self) -> None:
        bgr = np.zeros((64, 80, 3), dtype=np.uint8)
        bgr[:, :, 0] = 255
        out = preprocess_roi(bgr, target_size=(128, 128), is_bgr=True)
        self.assertEqual(out.shape, (128, 128, 3))
        self.assertEqual(out.dtype, np.float32)
        self.assertAlmostEqual(float(out[0, 0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(out[0, 0, 2]), 1.0, places=5)

    def test_custom_chronological_split_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            move_dir = root / "move"
            move_dir.mkdir()
            for i in range(20):
                cv2.imwrite(str(move_dir / f"img_{i:02d}.png"), np.zeros((32, 32, 3), np.uint8))

            tr, va, te = split_custom_dataset(root, classes=GESTURE_CLASSES)
            self.assertEqual(len(tr), 14)
            self.assertEqual(len(va), 3)
            self.assertEqual(len(te), 3)
            paths = [p for p, _ in tr + va + te]
            self.assertEqual(len(paths), len(set(paths)))

            x, y = load_dataset_arrays(te)
            self.assertEqual(x.shape, (3, 128, 128, 3))
            self.assertEqual(y.shape, (3,))

    def test_augmentation_tf_dataset_and_weights(self) -> None:
        aug = build_augmentation_layer()
        batch = np.random.rand(4, 128, 128, 3).astype(np.float32)
        self.assertEqual(tuple(aug(batch, training=True).shape), (4, 128, 128, 3))

        labels = np.array([0, 0, 0, 1], dtype=np.int32)
        weights = compute_class_weights(labels, num_classes=8)
        self.assertAlmostEqual(weights[1] / weights[0], 3.0, places=5)

        ds = build_tf_dataset(batch, labels, batch_size=2, shuffle=True, augment=True)
        xb, yb = next(iter(ds))
        self.assertEqual(tuple(xb.shape), (2, 128, 128, 3))
        self.assertEqual(tuple(yb.shape), (2,))
        self.assertGreaterEqual(float(xb.numpy().min()), 0.0)
        self.assertLessEqual(float(xb.numpy().max()), 1.0)


if __name__ == "__main__":
    unittest.main()
