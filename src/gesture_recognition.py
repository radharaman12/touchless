"""Phase 6: Real-time 2D CNN gesture inference with confidence thresholding and debouncing."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import time

import cv2
import numpy as np
import tensorflow as tf

from src.collect_data import GESTURE_CLASSES
from src.hand_segmentation import (
    VALID_METHODS,
    HandSegmenter,
    SegmentationConfig,
    SegmentationMethod,
    SegmentationResult,
)
from src.preprocessing import preprocess_roi
from src.webcam_capture import CaptureConfig, FPSCounter, WebcamCapture


@dataclass
class PredictionResult:
    label: str
    raw_label: str
    confidence: float
    probabilities: np.ndarray
    accepted: bool
    latency_ms: float
    segmentation: SegmentationResult


class GestureDebouncer:
    """Requires N consecutive matching predictions before switching the active gesture."""

    def __init__(self, min_frames: int = 3, initial_label: str = "no_hand") -> None:
        self.min_frames = max(1, int(min_frames))
        self.current_label = initial_label
        self._recent: deque[str] = deque(maxlen=self.min_frames)

    def update(self, label: str) -> str:
        self._recent.append(label)
        if len(self._recent) == self.min_frames and all(x == label for x in self._recent):
            self.current_label = label
        return self.current_label


def load_class_names(model_path: Path) -> tuple[str, ...]:
    """Load class names saved next to the model, falling back to GESTURE_CLASSES."""
    names_path = model_path.parent / "class_names.json"
    if names_path.exists():
        loaded = json.loads(names_path.read_text())
        if isinstance(loaded, list) and loaded:
            return tuple(str(x) for x in loaded)
    return GESTURE_CLASSES


class GestureRecognizer:
    """Real-time OpenCV ROI segmentation + Keras 2D CNN gesture classifier."""

    def __init__(
        self,
        model_path: Path = Path("models/gesture_cnn.keras"),
        seg_config: SegmentationConfig | None = None,
        confidence_threshold: float = 0.75,
        model: tf.keras.Model | None = None,
        class_names: tuple[str, ...] | None = None,
    ) -> None:
        self.model_path = model_path
        self.model = model if model is not None else tf.keras.models.load_model(model_path)
        self.class_names = class_names or load_class_names(model_path)
        self.segmenter = HandSegmenter(seg_config or SegmentationConfig())
        self.confidence_threshold = float(confidence_threshold)

        if isinstance(self.model, tf.keras.Model):
            self._infer = tf.function(
                lambda x: self.model(x, training=False),
                input_signature=[tf.TensorSpec(shape=(None, 128, 128, 3), dtype=tf.float32)],
            )
            _ = self._infer(np.zeros((1, 128, 128, 3), dtype=np.float32))
        else:
            self._infer = lambda x: self.model(x, training=False)

    def predict_roi(self, roi_bgr: np.ndarray) -> tuple[str, float, np.ndarray, float]:
        """Run 2D CNN inference on a cropped BGR hand ROI."""
        tensor = preprocess_roi(roi_bgr, is_bgr=True)[None, ...]
        t0 = time.perf_counter()
        probs = self._infer(tensor).numpy()[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        idx = int(np.argmax(probs))
        confidence = float(probs[idx])
        raw_label = self.class_names[idx]
        return raw_label, confidence, probs, latency_ms

    def predict_frame(self, frame: np.ndarray) -> PredictionResult:
        """Segment the hand from a BGR frame and classify its gesture."""
        seg = self.segmenter.segment(frame)
        if not seg.hand_detected or seg.roi_image is None:
            probs = np.zeros(len(self.class_names), dtype=np.float32)
            if "no_hand" in self.class_names:
                probs[self.class_names.index("no_hand")] = 1.0
            return PredictionResult(
                label="no_hand",
                raw_label="no_hand",
                confidence=1.0,
                probabilities=probs,
                accepted=False,
                latency_ms=0.0,
                segmentation=seg,
            )

        raw_label, confidence, probs, latency_ms = self.predict_roi(seg.roi_image)
        accepted = confidence >= self.confidence_threshold and raw_label != "no_hand"
        label = raw_label if confidence >= self.confidence_threshold else "uncertain"
        return PredictionResult(
            label=label,
            raw_label=raw_label,
            confidence=confidence,
            probabilities=probs,
            accepted=accepted,
            latency_ms=latency_ms,
            segmentation=seg,
        )

    def draw_prediction_hud(
        self,
        frame: np.ndarray,
        pred: PredictionResult,
        fps: float,
        stable_label: str | None = None,
    ) -> np.ndarray:
        """Draw segmentation overlay plus gesture prediction, confidence, and latency."""
        canvas = self.segmenter.draw_overlay(frame, pred.segmentation, fps=fps)
        color = (0, 255, 140) if pred.accepted else (0, 180, 255)
        stable_txt = f" | Stable: {stable_label}" if stable_label else ""
        info = f"Gesture: {pred.label} ({pred.confidence * 100:.1f}%){stable_txt} | {pred.latency_ms:.1f} ms"
        cv2.putText(canvas, info, (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2)
        return canvas


def run_inference(
    model_path: Path = Path("models/gesture_cnn.keras"),
    method: SegmentationMethod = "ycrcb",
    camera_index: int = 0,
    threshold: float = 0.75,
    debounce_frames: int = 3,
    mask_roi: bool = False,
) -> None:
    """Run real-time webcam CNN gesture recognition loop."""
    recognizer = GestureRecognizer(
        model_path=model_path,
        seg_config=SegmentationConfig(method=method, apply_mask_to_roi=mask_roi),
        confidence_threshold=threshold,
    )
    debouncer = GestureDebouncer(min_frames=debounce_frames)
    fps_counter = FPSCounter()
    method_idx = VALID_METHODS.index(method)

    with WebcamCapture(CaptureConfig(camera_index=camera_index)) as cam:
        try:
            while True:
                ok, frame = cam.read()
                if not ok or frame is None:
                    break
                pred = recognizer.predict_frame(frame)
                stable = debouncer.update(pred.label)
                vis = recognizer.draw_prediction_hud(
                    frame, pred, fps=fps_counter.tick(), stable_label=stable
                )
                cv2.imshow("Phase 6: Real-Time Gesture Recognition", vis)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    method_idx = (method_idx + 1) % len(VALID_METHODS)
                    recognizer.segmenter.set_method(VALID_METHODS[method_idx])
        finally:
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6: Real-time CNN inference.")
    parser.add_argument("--model-path", type=Path, default=Path("models/gesture_cnn.keras"))
    parser.add_argument("--method", choices=VALID_METHODS, default="ycrcb")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--debounce", type=int, default=3)
    parser.add_argument("--mask-roi", action="store_true")
    args = parser.parse_args()

    run_inference(
        model_path=args.model_path,
        method=args.method,
        camera_index=args.camera,
        threshold=args.threshold,
        debounce_frames=args.debounce,
        mask_roi=args.mask_roi,
    )


if __name__ == "__main__":
    main()
