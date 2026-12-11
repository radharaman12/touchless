"""Phase 3: Custom webcam dataset collection tool using OpenCV ROI extraction."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np

from src.hand_segmentation import (
    VALID_METHODS,
    HandSegmenter,
    SegmentationConfig,
    SegmentationMethod,
    SegmentationResult,
    pad_to_square,
)
from src.webcam_capture import CaptureConfig, FPSCounter, WebcamCapture

GESTURE_CLASSES: tuple[str, ...] = (
    "move",
    "left_click",
    "right_click",
    "scroll",
    "pause",
    "volume",
    "activate",
    "no_hand",
)

GESTURE_HINTS: dict[str, str] = {
    "move": "Index finger up",
    "left_click": "Thumb + index pinch",
    "right_click": "Thumb + middle pinch",
    "scroll": "Two fingers up",
    "pause": "Closed fist",
    "volume": "Three fingers up",
    "activate": "Open palm",
    "no_hand": "Background / no hand",
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def ensure_dataset_dirs(dataset_dir: Path) -> dict[str, Path]:
    """Create all 8 gesture directories under dataset_dir and return their paths."""
    dirs: dict[str, Path] = {}
    for cls in GESTURE_CLASSES:
        path = dataset_dir / cls
        path.mkdir(parents=True, exist_ok=True)
        dirs[cls] = path
    return dirs


def count_samples(dataset_dir: Path) -> dict[str, int]:
    """Count image files currently stored per gesture class."""
    counts: dict[str, int] = {}
    for cls in GESTURE_CLASSES:
        cls_dir = dataset_dir / cls
        if not cls_dir.exists():
            counts[cls] = 0
        else:
            counts[cls] = sum(
                1 for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
    return counts


def extract_collection_roi(
    frame: np.ndarray,
    result: SegmentationResult,
    class_name: str,
    image_size: int = 128,
) -> np.ndarray | None:
    """Extract and resize the ROI image to save for the target gesture class."""
    if class_name == "no_hand":
        sx, sy, sw, sh = result.search_box
        crop = frame[sy : sy + sh, sx : sx + sw]
        if crop.size == 0:
            return None
        roi = pad_to_square(crop)
    else:
        if not result.hand_detected or result.roi_image is None:
            return None
        roi = result.roi_image

    return cv2.resize(roi, (image_size, image_size), interpolation=cv2.INTER_AREA)


def save_sample(roi_bgr: np.ndarray, class_dir: Path) -> Path:
    """Save a single ROI sample as a timestamped PNG file."""
    class_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_path = class_dir / f"{class_dir.name}_{ts}.png"
    cv2.imwrite(str(out_path), roi_bgr)
    return out_path


def draw_collection_hud(
    canvas: np.ndarray,
    active_class: str,
    counts: dict[str, int],
    capturing: bool,
    target_per_class: int,
) -> np.ndarray:
    """Overlay active gesture, capture status, and per-class counts onto canvas."""
    h, w = canvas.shape[:2]
    state = "REC" if capturing else "READY"
    state_color = (0, 0, 255) if capturing else (0, 255, 140)
    hint = GESTURE_HINTS[active_class]

    cv2.putText(
        canvas,
        f"[{state}] Class: {active_class} ({hint}) | {counts[active_class]}/{target_per_class}",
        (12, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        state_color,
        2,
    )

    for idx, cls in enumerate(GESTURE_CLASSES):
        color = (0, 255, 255) if cls == active_class else (220, 220, 220)
        cv2.putText(
            canvas,
            f"[{idx + 1}] {cls}: {counts[cls]}",
            (12, 86 + idx * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
        )

    cv2.putText(
        canvas,
        "[1-8] Class  [SPACE] Auto  [C] Single  [S] SegMethod  [Q] Quit",
        (12, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (240, 240, 240),
        1,
    )
    return canvas


def run_collector(
    dataset_dir: Path,
    method: SegmentationMethod = "ycrcb",
    camera_index: int = 0,
    target_per_class: int = 300,
    capture_interval: float = 0.15,
    image_size: int = 128,
    mask_roi: bool = False,
) -> None:
    """Run interactive webcam dataset collection across all 8 gesture classes."""
    class_dirs = ensure_dataset_dirs(dataset_dir)
    counts = count_samples(dataset_dir)

    segmenter = HandSegmenter(
        SegmentationConfig(method=method, apply_mask_to_roi=mask_roi)
    )
    fps_counter = FPSCounter()

    active_idx = 0
    capturing = False
    last_save_time = 0.0
    method_idx = VALID_METHODS.index(method)

    with WebcamCapture(CaptureConfig(camera_index=camera_index)) as cam:
        try:
            while True:
                ok, frame = cam.read()
                if not ok or frame is None:
                    break

                active_class = GESTURE_CLASSES[active_idx]
                result = segmenter.segment(frame)
                now = time.perf_counter()

                if capturing and (now - last_save_time) >= capture_interval:
                    if counts[active_class] < target_per_class:
                        roi = extract_collection_roi(frame, result, active_class, image_size)
                        if roi is not None:
                            save_sample(roi, class_dirs[active_class])
                            counts[active_class] += 1
                            last_save_time = now
                    else:
                        capturing = False

                vis = segmenter.draw_overlay(frame, result, fps=fps_counter.tick(now))
                draw_collection_hud(vis, active_class, counts, capturing, target_per_class)
                cv2.imshow("Phase 3: Dataset Collection", vis)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if ord("1") <= key <= ord("8"):
                    active_idx = key - ord("1")
                    capturing = False
                elif key == ord(" "):
                    capturing = not capturing
                elif key == ord("c"):
                    roi = extract_collection_roi(frame, result, active_class, image_size)
                    if roi is not None:
                        save_sample(roi, class_dirs[active_class])
                        counts[active_class] += 1
                elif key == ord("s"):
                    method_idx = (method_idx + 1) % len(VALID_METHODS)
                    segmenter.set_method(VALID_METHODS[method_idx])
        finally:
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: Custom dataset collection.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--method", choices=VALID_METHODS, default="ycrcb")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--target", type=int, default=300)
    parser.add_argument("--interval", type=float, default=0.15)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--mask-roi", action="store_true")
    args = parser.parse_args()

    run_collector(
        dataset_dir=args.dataset_dir,
        method=args.method,
        camera_index=args.camera,
        target_per_class=args.target,
        capture_interval=args.interval,
        image_size=args.image_size,
        mask_roi=args.mask_roi,
    )


if __name__ == "__main__":
    main()
