"""Unit tests for Phase 7 virtual mouse controller and safety logic."""

from __future__ import annotations

import unittest

import numpy as np

from src.gesture_recognition import PredictionResult
from src.hand_segmentation import SegmentationResult
from src.virtual_mouse import VirtualMouseConfig, VirtualMouseController


class _FakeMouseBackend:
    def __init__(self, width: int = 1920, height: int = 1080) -> None:
        self.size = (width, height)
        self.moves: list[tuple[int, int]] = []
        self.left_clicks = 0
        self.right_clicks = 0
        self.scrolls: list[int] = []
        self.volume_steps: list[int] = []

    def screen_size(self) -> tuple[int, int]:
        return self.size

    def move_to(self, x: int, y: int) -> None:
        self.moves.append((x, y))

    def left_click(self) -> None:
        self.left_clicks += 1

    def right_click(self) -> None:
        self.right_clicks += 1

    def scroll(self, clicks: int) -> None:
        self.scrolls.append(clicks)

    def change_volume(self, delta_steps: int) -> None:
        self.volume_steps.append(delta_steps)


def _pred(label: str, centroid: tuple[int, int] | None = (460, 240)) -> PredictionResult:
    seg = SegmentationResult(
        hand_detected=label != "no_hand",
        roi_image=None,
        bbox=None,
        contour=None,
        mask=np.zeros((480, 640), dtype=np.uint8),
        search_box=(320, 60, 280, 360),
        centroid=centroid,
    )
    return PredictionResult(
        label=label,
        raw_label=label,
        confidence=0.95,
        probabilities=np.zeros(8, dtype=np.float32),
        accepted=label not in ("no_hand", "uncertain"),
        latency_ms=5.0,
        segmentation=seg,
    )


class TestVirtualMouse(unittest.TestCase):
    def _activate(self, ctrl: VirtualMouseController, t: float = 1.0) -> float:
        for _ in range(3):
            ctrl.process(_pred("activate"), now=t)
            t += 0.05
        return t

    def test_standby_activate_pause_and_emergency_stop(self) -> None:
        backend = _FakeMouseBackend()
        ctrl = VirtualMouseController(backend=backend, config=VirtualMouseConfig(debounce_frames=3))

        # Cannot move before activate gesture.
        for i in range(3):
            status = ctrl.process(_pred("move"), now=0.1 * i)
        self.assertEqual(status, "STANDBY (show open palm)")
        self.assertEqual(backend.moves, [])

        t = self._activate(ctrl, t=1.0)
        self.assertTrue(ctrl.is_active)

        for _ in range(3):
            ctrl.process(_pred("move", (460, 240)), now=t)
            t += 0.05
        self.assertEqual(len(backend.moves), 1)

        for _ in range(3):
            status = ctrl.process(_pred("pause"), now=t)
            t += 0.05
        self.assertEqual(status, "PAUSED")
        self.assertFalse(ctrl.is_active)

        ctrl.trigger_emergency_stop()
        self.assertEqual(ctrl.process(_pred("activate"), now=t + 1.0), "EMERGENCY STOP")

    def test_click_edge_triggered_and_cooldown(self) -> None:
        backend = _FakeMouseBackend()
        ctrl = VirtualMouseController(
            backend=backend,
            config=VirtualMouseConfig(debounce_frames=2, click_cooldown_s=0.5),
        )
        t = 1.0
        for _ in range(2):
            ctrl.process(_pred("activate"), now=t)
            t += 0.05

        # Holding left_click triggers only one click.
        for _ in range(5):
            ctrl.process(_pred("left_click"), now=t)
            t += 0.05
        self.assertEqual(backend.left_clicks, 1)

        # Transition through move, then right_click after cooldown.
        t += 0.6
        for _ in range(2):
            ctrl.process(_pred("move"), now=t)
            t += 0.05
        for _ in range(3):
            ctrl.process(_pred("right_click"), now=t)
            t += 0.05
        self.assertEqual(backend.right_clicks, 1)

    def test_scroll_and_volume(self) -> None:
        backend = _FakeMouseBackend()
        ctrl = VirtualMouseController(
            backend=backend,
            config=VirtualMouseConfig(
                debounce_frames=2,
                scroll_interval_s=0.05,
                scroll_sensitivity=20.0,
                volume_interval_s=0.05,
                volume_deadzone_px=10.0,
            ),
        )
        t = 1.0
        for _ in range(2):
            ctrl.process(_pred("activate"), now=t)
            t += 0.05

        # Enter scroll at y=240, move hand up to y=180 (+3 clicks).
        for _ in range(2):
            ctrl.process(_pred("scroll", (460, 240)), now=t)
            t += 0.06
        ctrl.process(_pred("scroll", (460, 180)), now=t)
        self.assertEqual(backend.scrolls, [3])

        t += 0.1
        for _ in range(2):
            ctrl.process(_pred("volume", (460, 240)), now=t)
            t += 0.06
        ctrl.process(_pred("volume", (460, 210)), now=t + 0.1)
        self.assertEqual(backend.volume_steps, [1])


if __name__ == "__main__":
    unittest.main()
