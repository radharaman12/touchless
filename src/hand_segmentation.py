"""Configurable OpenCV hand segmentation and ROI extraction (no landmarks)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from typing import Literal

import cv2
import numpy as np

from src.webcam_capture import CaptureConfig, FPSCounter, WebcamCapture

SegmentationMethod = Literal["ycrcb", "hsv", "combined", "bg_sub", "roi_box"]
VALID_METHODS: tuple[SegmentationMethod, ...] = (
    "ycrcb",
    "hsv",
    "combined",
    "bg_sub",
    "roi_box",
)


@dataclass
class SegmentationConfig:
    method: SegmentationMethod = "ycrcb"
    roi_box_rel: tuple[float, float, float, float] | None = (0.55, 0.14, 0.42, 0.72)

    ycrcb_lower: tuple[int, int, int] = (0, 133, 77)
    ycrcb_upper: tuple[int, int, int] = (255, 173, 127)

    hsv_lower: tuple[int, int, int] = (0, 30, 50)
    hsv_upper: tuple[int, int, int] = (25, 220, 255)
    hsv_wrap_lower: tuple[int, int, int] = (165, 30, 50)
    hsv_wrap_upper: tuple[int, int, int] = (180, 220, 255)

    blur_ksize: int = 5
    morph_ksize: int = 5
    min_contour_area: int = 2500
    bbox_padding_ratio: float = 0.15
    make_square: bool = True
    apply_mask_to_roi: bool = False


@dataclass
class SegmentationResult:
    hand_detected: bool
    roi_image: np.ndarray | None
    bbox: tuple[int, int, int, int] | None
    contour: np.ndarray | None
    mask: np.ndarray
    search_box: tuple[int, int, int, int]
    centroid: tuple[int, int] | None


def resolve_search_box(
    frame_shape: tuple[int, ...],
    roi_box_rel: tuple[float, float, float, float] | None,
) -> tuple[int, int, int, int]:
    h, w = frame_shape[:2]
    if roi_box_rel is None:
        return (0, 0, w, h)
    rx, ry, rw, rh = roi_box_rel
    x1 = max(0, min(w - 1, int(round(rx * w))))
    y1 = max(0, min(h - 1, int(round(ry * h))))
    x2 = max(x1 + 1, min(w, int(round((rx + rw) * w))))
    y2 = max(y1 + 1, min(h, int(round((ry + rh) * h))))
    return (x1, y1, x2 - x1, y2 - y1)


def compute_padded_bbox(
    raw_bbox: tuple[int, int, int, int],
    bounds_shape: tuple[int, int],
    padding_ratio: float = 0.15,
    make_square: bool = True,
) -> tuple[int, int, int, int]:
    bx, by, bw, bh = raw_bbox
    max_h, max_w = bounds_shape
    pw, ph = int(round(bw * padding_ratio)), int(round(bh * padding_ratio))
    x1, y1, x2, y2 = bx - pw, by - ph, bx + bw + pw, by + bh + ph

    if make_square:
        side = max(x2 - x1, y2 - y1)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        x1, y1 = int(round(cx - side / 2.0)), int(round(cy - side / 2.0))
        x2, y2 = x1 + side, y1 + side
        if x1 < 0:
            x2, x1 = x2 - x1, 0
        if y1 < 0:
            y2, y1 = y2 - y1, 0
        if x2 > max_w:
            x1, x2 = max(0, x1 - (x2 - max_w)), max_w
        if y2 > max_h:
            y1, y2 = max(0, y1 - (y2 - max_h)), max_h

    x1 = max(0, min(max_w - 1, x1))
    y1 = max(0, min(max_h - 1, y1))
    x2 = max(x1 + 1, min(max_w, x2))
    y2 = max(y1 + 1, min(max_h, y2))
    return (x1, y1, x2 - x1, y2 - y1)


def pad_to_square(image: np.ndarray, pad_value: int = 0) -> np.ndarray:
    h, w = image.shape[:2]
    if h == w:
        return image
    side = max(h, w)
    top = (side - h) // 2
    left = (side - w) // 2
    val = (pad_value,) * 3 if image.ndim == 3 else pad_value
    return cv2.copyMakeBorder(
        image, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=val
    )


class HandSegmenter:
    """Configurable OpenCV hand segmentation and ROI extractor."""

    def __init__(self, config: SegmentationConfig | None = None) -> None:
        self.config = config or SegmentationConfig()
        if self.config.method not in VALID_METHODS:
            raise ValueError(f"Unsupported method '{self.config.method}'.")
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=400, varThreshold=32.0, detectShadows=False
        )

    def set_method(self, method: SegmentationMethod) -> None:
        if method not in VALID_METHODS:
            raise ValueError(f"Unsupported method '{method}'.")
        self.config = replace(self.config, method=method)
        if method == "bg_sub":
            self._bg_sub = cv2.createBackgroundSubtractorMOG2(
                history=400, varThreshold=32.0, detectShadows=False
            )

    def _skin_mask_ycrcb(self, bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        return cv2.inRange(
            ycrcb,
            np.array(self.config.ycrcb_lower, dtype=np.uint8),
            np.array(self.config.ycrcb_upper, dtype=np.uint8),
        )

    def _skin_mask_hsv(self, bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(
            hsv,
            np.array(self.config.hsv_lower, dtype=np.uint8),
            np.array(self.config.hsv_upper, dtype=np.uint8),
        )
        m2 = cv2.inRange(
            hsv,
            np.array(self.config.hsv_wrap_lower, dtype=np.uint8),
            np.array(self.config.hsv_wrap_upper, dtype=np.uint8),
        )
        return cv2.bitwise_or(m1, m2)

    def _compute_mask(self, region_bgr: np.ndarray) -> np.ndarray:
        k = self.config.blur_ksize | 1
        blurred = cv2.GaussianBlur(region_bgr, (k, k), 0)
        method = self.config.method

        if method == "ycrcb":
            mask = self._skin_mask_ycrcb(blurred)
        elif method == "hsv":
            mask = self._skin_mask_hsv(blurred)
        elif method == "combined":
            mask = cv2.bitwise_and(
                self._skin_mask_ycrcb(blurred), self._skin_mask_hsv(blurred)
            )
        elif method == "bg_sub":
            fg = self._bg_sub.apply(blurred, learningRate=0.002)
            _, mask = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        else:  # roi_box
            return np.full(region_bgr.shape[:2], 255, dtype=np.uint8)

        mk = self.config.morph_ksize | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    def segment(self, frame: np.ndarray) -> SegmentationResult:
        fh, fw = frame.shape[:2]
        sx, sy, sw, sh = resolve_search_box(frame.shape, self.config.roi_box_rel)
        region = frame[sy : sy + sh, sx : sx + sw]

        region_mask = self._compute_mask(region)
        full_mask = np.zeros((fh, fw), dtype=np.uint8)
        full_mask[sy : sy + sh, sx : sx + sw] = region_mask

        if self.config.method == "roi_box":
            roi = pad_to_square(region.copy()) if self.config.make_square else region.copy()
            return SegmentationResult(
                True, roi, (sx, sy, sw, sh), None, full_mask, (sx, sy, sw, sh),
                (sx + sw // 2, sy + sh // 2),
            )

        contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = max(contours, key=cv2.contourArea) if contours else None
        if best is None or cv2.contourArea(best) < self.config.min_contour_area:
            return SegmentationResult(
                False, None, None, None, full_mask, (sx, sy, sw, sh), None
            )

        global_contour = best + np.array([[[sx, sy]]], dtype=best.dtype)
        bbox = compute_padded_bbox(
            cv2.boundingRect(global_contour),
            bounds_shape=(fh, fw),
            padding_ratio=self.config.bbox_padding_ratio,
            make_square=self.config.make_square,
        )
        bx, by, bw, bh = bbox
        roi = frame[by : by + bh, bx : bx + bw].copy()

        if self.config.apply_mask_to_roi:
            hand_mask = np.zeros((fh, fw), dtype=np.uint8)
            cv2.drawContours(hand_mask, [global_contour], -1, 255, thickness=cv2.FILLED)
            roi = cv2.bitwise_and(roi, roi, mask=hand_mask[by : by + bh, bx : bx + bw])

        if self.config.make_square:
            roi = pad_to_square(roi)

        m = cv2.moments(global_contour)
        centroid = (
            (int(round(m["m10"] / m["m00"])), int(round(m["m01"] / m["m00"])))
            if m["m00"] > 0
            else (bx + bw // 2, by + bh // 2)
        )
        return SegmentationResult(
            True, roi, bbox, global_contour, full_mask, (sx, sy, sw, sh), centroid
        )

    def draw_overlay(
        self, frame: np.ndarray, result: SegmentationResult, fps: float | None = None
    ) -> np.ndarray:
        canvas = frame.copy()
        sx, sy, sw, sh = result.search_box
        cv2.rectangle(canvas, (sx, sy), (sx + sw, sy + sh), (255, 180, 0), 2)

        if result.hand_detected and result.bbox is not None:
            bx, by, bw, bh = result.bbox
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
            if result.contour is not None:
                cv2.drawContours(canvas, [result.contour], -1, (0, 220, 255), 2)
            if result.centroid is not None:
                cv2.circle(canvas, result.centroid, 5, (0, 0, 255), -1)

        status = "HAND" if result.hand_detected else "NO HAND"
        fps_txt = f" | FPS: {fps:4.1f}" if fps is not None else ""
        header = f"Method: {self.config.method} | {status}{fps_txt} | [1-5] Method [Q] Quit"
        cv2.putText(canvas, header, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 140), 2)
        return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenCV hand segmentation demo.")
    parser.add_argument("--method", choices=VALID_METHODS, default="ycrcb")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--full-frame", action="store_true")
    parser.add_argument("--mask-roi", action="store_true")
    args = parser.parse_args()

    segmenter = HandSegmenter(
        SegmentationConfig(
            method=args.method,
            roi_box_rel=None if args.full_frame else (0.55, 0.14, 0.42, 0.72),
            apply_mask_to_roi=args.mask_roi,
        )
    )
    fps = FPSCounter()

    with WebcamCapture(CaptureConfig(camera_index=args.camera)) as cam:
        try:
            while True:
                ok, frame = cam.read()
                if not ok or frame is None:
                    break
                vis = segmenter.draw_overlay(frame, segmenter.segment(frame), fps=fps.tick())
                cv2.imshow("Hand Segmentation", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if ord("1") <= key <= ord("5"):
                    segmenter.set_method(VALID_METHODS[key - ord("1")])
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
