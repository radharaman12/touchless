"""OpenCV webcam capture and rolling FPS counter."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import time
from typing import Callable

import cv2
import numpy as np


class FPSCounter:
    """Computes smoothed FPS over a sliding window of timestamps."""

    def __init__(self, window_size: int = 30) -> None:
        self._timestamps: deque[float] = deque(maxlen=max(2, window_size))

    def tick(self, now: float | None = None) -> float:
        ts = time.perf_counter() if now is None else now
        self._timestamps.append(ts)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        return (len(self._timestamps) - 1) / elapsed if elapsed > 0.0 else 0.0


@dataclass(frozen=True)
class CaptureConfig:
    camera_index: int = 0
    width: int = 640
    height: int = 480
    target_fps: int = 30
    mirror: bool = True


class WebcamCapture:
    """Context-managed OpenCV VideoCapture wrapper."""

    def __init__(
        self,
        config: CaptureConfig | None = None,
        capture_factory: Callable[[int], cv2.VideoCapture] | None = None,
    ) -> None:
        self.config = config or CaptureConfig()
        self.mirror = self.config.mirror
        self._capture_factory = capture_factory or cv2.VideoCapture
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> "WebcamCapture":
        if self._cap is not None and self._cap.isOpened():
            return self
        cap = self._capture_factory(self.config.camera_index)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise RuntimeError(f"Unable to open webcam at index {self.config.camera_index}.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        cap.set(cv2.CAP_PROP_FPS, self.config.target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        return self

    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.is_opened():
            raise RuntimeError("Webcam is not opened.")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None
        return True, cv2.flip(frame, 1) if self.mirror else frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "WebcamCapture":
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenCV webcam capture preview.")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    fps = FPSCounter()
    with WebcamCapture(CaptureConfig(camera_index=args.camera)) as cam:
        try:
            while True:
                ok, frame = cam.read()
                if not ok or frame is None:
                    break
                cv2.putText(
                    frame,
                    f"FPS: {fps.tick():4.1f} | [M] Mirror [Q] Quit",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 140),
                    2,
                )
                cv2.imshow("Webcam Capture", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("m"):
                    cam.mirror = not cam.mirror
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
