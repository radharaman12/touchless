"""Unit tests for webcam capture."""

from __future__ import annotations

import unittest

import numpy as np

from src.webcam_capture import CaptureConfig, FPSCounter, WebcamCapture


class _FakeVideoCapture:
    def __init__(self, opened: bool = True, width: int = 320, height: int = 240) -> None:
        self._opened = opened
        self.released = False
        self._frame = np.zeros((height, width, 3), dtype=np.uint8)
        self._frame[:, width // 2 :, 2] = 255

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop: int, value: float) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        return (True, self._frame.copy()) if self._opened else (False, None)  # type: ignore[return-value]

    def release(self) -> None:
        self._opened = False
        self.released = True


class TestWebcamCapture(unittest.TestCase):
    def test_fps_counter(self) -> None:
        counter = FPSCounter(window_size=5)
        self.assertEqual(counter.tick(1.0), 0.0)
        for t in (1.05, 1.10, 1.15, 1.20):
            fps = counter.tick(t)
        self.assertAlmostEqual(fps, 20.0, places=5)

    def test_mirror_flip(self) -> None:
        fake = _FakeVideoCapture(opened=True, width=320, height=240)
        with WebcamCapture(CaptureConfig(width=320, height=240, mirror=True), lambda _: fake) as cam:
            ok, frame = cam.read()
            self.assertTrue(ok)
            self.assertEqual(int(frame[10, 10, 2]), 255)
            cam.mirror = False
            ok, frame = cam.read()
            self.assertTrue(ok)
            self.assertEqual(int(frame[10, 10, 2]), 0)
        self.assertTrue(fake.released)

    def test_open_failure_raises(self) -> None:
        fake = _FakeVideoCapture(opened=False)
        with self.assertRaises(RuntimeError):
            WebcamCapture(capture_factory=lambda _: fake).open()
        self.assertTrue(fake.released)


if __name__ == "__main__":
    unittest.main()
