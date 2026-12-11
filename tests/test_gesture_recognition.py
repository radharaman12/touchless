"""Unit tests for Phase 6 real-time CNN gesture recognition."""

from __future__ import annotations

from pathlib import Path
import unittest

import cv2
import numpy as np

from src.collect_data import GESTURE_CLASSES
from src.gesture_recognition import GestureDebouncer, GestureRecognizer
from src.hand_segmentation import SegmentationConfig


class _StubModel:
    """Deterministic stub returning high confidence for a chosen class index."""

    def __init__(self, target_idx: int, conf: float = 0.92) -> None:
        self.target_idx = target_idx
        self.conf = conf

    def __call__(self, x: np.ndarray, training: bool = False):
        probs = np.full((len(x), len(GESTURE_CLASSES)), (1.0 - self.conf) / 7.0, dtype=np.float32)
        probs[:, self.target_idx] = self.conf

        class _Tensor:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = arr

            def numpy(self) -> np.ndarray:
                return self._arr

        return _Tensor(probs)


class TestGestureRecognition(unittest.TestCase):
    def test_debouncer_requires_consecutive_frames(self) -> None:
        debouncer = GestureDebouncer(min_frames=3, initial_label="no_hand")
        self.assertEqual(debouncer.update("move"), "no_hand")
        self.assertEqual(debouncer.update("move"), "no_hand")
        self.assertEqual(debouncer.update("move"), "move")
        self.assertEqual(debouncer.update("left_click"), "move")

    def test_predict_frame_threshold_and_no_hand(self) -> None:
        blank = np.full((480, 640, 3), (20, 40, 20), dtype=np.uint8)
        hand_frame = blank.copy()
        cv2.circle(hand_frame, (470, 270), 60, (140, 175, 225), -1)

        rec = GestureRecognizer(
            seg_config=SegmentationConfig(method="ycrcb", min_contour_area=1500),
            confidence_threshold=0.75,
            model=_StubModel(target_idx=0, conf=0.92),
            class_names=GESTURE_CLASSES,
        )
        no_hand_pred = rec.predict_frame(blank)
        self.assertEqual(no_hand_pred.label, "no_hand")
        self.assertFalse(no_hand_pred.accepted)

        hand_pred = rec.predict_frame(hand_frame)
        self.assertEqual(hand_pred.label, "move")
        self.assertTrue(hand_pred.accepted)

        low_conf_rec = GestureRecognizer(
            seg_config=SegmentationConfig(method="ycrcb", min_contour_area=1500),
            confidence_threshold=0.75,
            model=_StubModel(target_idx=1, conf=0.40),
            class_names=GESTURE_CLASSES,
        )
        uncertain = low_conf_rec.predict_frame(hand_frame)
        self.assertEqual(uncertain.label, "uncertain")
        self.assertFalse(uncertain.accepted)

    def test_trained_model_roi_inference_smoke(self) -> None:
        model_path = Path("models/gesture_cnn.keras")
        sample_path = next(Path("dataset/move").glob("*.png"), None)
        if not model_path.exists() or sample_path is None:
            self.skipTest("Trained model or dataset sample not available")

        rec = GestureRecognizer(model_path=model_path, confidence_threshold=0.5)
        roi = cv2.imread(str(sample_path))
        label, conf, probs, latency_ms = rec.predict_roi(roi)
        self.assertEqual(probs.shape, (8,))
        self.assertIn(label, GESTURE_CLASSES)
        self.assertGreater(conf, 0.0)
        self.assertGreater(latency_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
