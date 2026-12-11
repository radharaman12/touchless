"""Phase 7: Virtual mouse integration with PyAutoGUI, smoothing, and safety controls."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import time
from typing import Protocol

import cv2
import numpy as np

from src.gesture_recognition import GestureDebouncer, GestureRecognizer, PredictionResult
from src.hand_segmentation import VALID_METHODS, SegmentationConfig, SegmentationMethod
from src.webcam_capture import CaptureConfig, FPSCounter, WebcamCapture


class MouseBackend(Protocol):
    def screen_size(self) -> tuple[int, int]: ...
    def move_to(self, x: int, y: int) -> None: ...
    def left_click(self) -> None: ...
    def right_click(self) -> None: ...
    def scroll(self, clicks: int) -> None: ...
    def change_volume(self, delta_steps: int) -> None: ...


class PyAutoGUIBackend:
    """OS mouse/volume automation backend powered by PyAutoGUI."""

    def __init__(self) -> None:
        import pyautogui

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.0
        self._pg = pyautogui

    def screen_size(self) -> tuple[int, int]:
        w, h = self._pg.size()
        return int(w), int(h)

    def move_to(self, x: int, y: int) -> None:
        self._pg.moveTo(x, y, _pause=False)

    def left_click(self) -> None:
        self._pg.click(button="left", _pause=False)

    def right_click(self) -> None:
        self._pg.click(button="right", _pause=False)

    def scroll(self, clicks: int) -> None:
        if clicks != 0:
            self._pg.scroll(clicks, _pause=False)

    def change_volume(self, delta_steps: int) -> None:
        if delta_steps == 0:
            return
        if sys.platform == "darwin":
            delta_pct = delta_steps * 5
            script = (
                f"set cur to output volume of (get volume settings)\n"
                f"set nxt to cur + ({delta_pct})\n"
                f"if nxt < 0 then set nxt to 0\n"
                f"if nxt > 100 then set nxt to 100\n"
                f"set volume output volume nxt"
            )
            subprocess.Popen(["osascript", "-e", script])
            return

        key = "volumeup" if delta_steps > 0 else "volumedown"
        for _ in range(abs(delta_steps)):
            self._pg.press(key, _pause=False)


@dataclass
class VirtualMouseConfig:
    confidence_threshold: float = 0.70
    debounce_frames: int = 3
    min_alpha: float = 0.18
    max_alpha: float = 0.65
    velocity_scale_px: float = 120.0
    move_deadzone_px: float = 2.0
    roi_margin: float = 0.18
    click_cooldown_s: float = 0.65
    scroll_interval_s: float = 0.12
    scroll_sensitivity: float = 35.0
    volume_interval_s: float = 0.25
    volume_deadzone_px: float = 12.0


class VirtualMouseController:
    """State machine mapping stabilized hand gestures and centroids to OS actions."""

    def __init__(
        self,
        backend: MouseBackend | None = None,
        config: VirtualMouseConfig | None = None,
    ) -> None:
        self.backend: MouseBackend = backend or PyAutoGUIBackend()
        self.config = config or VirtualMouseConfig()
        self.debouncer = GestureDebouncer(min_frames=self.config.debounce_frames)
        self._screen_size = self.backend.screen_size()

        self.manual_enabled: bool = True
        self.gesture_active: bool = False
        self.emergency_stopped: bool = False

        self._smooth_x: float | None = None
        self._smooth_y: float | None = None
        self._last_sent_x: int | None = None
        self._last_sent_y: int | None = None
        self._prev_stable: str = "no_hand"
        self._last_click_time: float = 0.0
        self._last_scroll_time: float = 0.0
        self._last_volume_time: float = 0.0
        self._anchor_y: int | None = None

    @property
    def is_active(self) -> bool:
        return self.manual_enabled and self.gesture_active and not self.emergency_stopped

    def toggle_manual(self) -> bool:
        self.manual_enabled = not self.manual_enabled
        if not self.manual_enabled:
            self._reset_motion_state()
        return self.manual_enabled

    def trigger_emergency_stop(self) -> None:
        self.emergency_stopped = True
        self.manual_enabled = False
        self.gesture_active = False
        self._reset_motion_state()

    def _reset_motion_state(self) -> None:
        self._anchor_y = None
        self._smooth_x = None
        self._smooth_y = None
        self._last_sent_x = None
        self._last_sent_y = None

    def _map_centroid_to_screen(
        self, centroid: tuple[int, int], search_box: tuple[int, int, int, int]
    ) -> tuple[int, int]:
        sx, sy, sw, sh = search_box
        margin = self.config.roi_margin
        x_min, x_max = sx + sw * margin, sx + sw * (1.0 - margin)
        y_min, y_max = sy + sh * margin, sy + sh * (1.0 - margin)

        nx = float(np.clip((centroid[0] - x_min) / max(1.0, x_max - x_min), 0.0, 1.0))
        ny = float(np.clip((centroid[1] - y_min) / max(1.0, y_max - y_min), 0.0, 1.0))

        screen_w, screen_h = self._screen_size
        return int(round(nx * (screen_w - 1))), int(round(ny * (screen_h - 1)))

    def process(self, pred: PredictionResult, now: float | None = None) -> str:
        """Process one prediction frame, execute safe action, and return action status."""
        t = time.perf_counter() if now is None else now
        if self.emergency_stopped:
            return "EMERGENCY STOP"

        stable = self.debouncer.update(pred.label)
        entered_new = stable != self._prev_stable

        if not self.manual_enabled:
            self._prev_stable = stable
            return "MANUAL OFF"

        if stable == "activate":
            self.gesture_active = True
            self._anchor_y = None
            self._prev_stable = stable
            return "ACTIVATED"

        if stable == "pause":
            self.gesture_active = False
            self._reset_motion_state()
            self._prev_stable = stable
            return "PAUSED"

        if not self.gesture_active:
            self._prev_stable = stable
            return "STANDBY (show open palm)"

        if stable in ("no_hand", "uncertain"):
            self._anchor_y = None
            self._prev_stable = stable
            return "IDLE"

        centroid = pred.segmentation.centroid
        action_status = "ACTIVE"

        if stable == "move" and centroid is not None:
            self._anchor_y = None
            tx, ty = self._map_centroid_to_screen(centroid, pred.segmentation.search_box)
            if self._smooth_x is None or self._smooth_y is None:
                self._smooth_x, self._smooth_y = float(tx), float(ty)
            else:
                dist = float(np.hypot(tx - self._smooth_x, ty - self._smooth_y))
                ratio = min(1.0, dist / max(1.0, self.config.velocity_scale_px))
                alpha = self.config.min_alpha + ratio * (
                    self.config.max_alpha - self.config.min_alpha
                )
                self._smooth_x = alpha * tx + (1.0 - alpha) * self._smooth_x
                self._smooth_y = alpha * ty + (1.0 - alpha) * self._smooth_y

            cur_x, cur_y = int(round(self._smooth_x)), int(round(self._smooth_y))
            moved = (
                self._last_sent_x is None
                or self._last_sent_y is None
                or np.hypot(cur_x - self._last_sent_x, cur_y - self._last_sent_y)
                >= self.config.move_deadzone_px
            )
            if moved:
                self.backend.move_to(cur_x, cur_y)
                self._last_sent_x, self._last_sent_y = cur_x, cur_y
            action_status = f"MOVE ({cur_x}, {cur_y})"

        elif stable == "left_click":
            self._anchor_y = None
            if entered_new and (t - self._last_click_time) >= self.config.click_cooldown_s:
                self.backend.left_click()
                self._last_click_time = t
                action_status = "LEFT CLICK"
            else:
                action_status = "LEFT CLICK (hold)"

        elif stable == "right_click":
            self._anchor_y = None
            if entered_new and (t - self._last_click_time) >= self.config.click_cooldown_s:
                self.backend.right_click()
                self._last_click_time = t
                action_status = "RIGHT CLICK"
            else:
                action_status = "RIGHT CLICK (hold)"

        elif stable == "scroll" and centroid is not None:
            if entered_new or self._anchor_y is None:
                self._anchor_y = centroid[1]
            elif (t - self._last_scroll_time) >= self.config.scroll_interval_s:
                dy = self._anchor_y - centroid[1]
                clicks = int(round(dy / max(1.0, self.config.scroll_sensitivity)))
                if clicks != 0:
                    self.backend.scroll(clicks)
                    self._last_scroll_time = t
                    action_status = f"SCROLL ({clicks:+d})"
                else:
                    action_status = "SCROLL (neutral)"

        elif stable == "volume" and centroid is not None:
            if entered_new or self._anchor_y is None:
                self._anchor_y = centroid[1]
            elif (t - self._last_volume_time) >= self.config.volume_interval_s:
                dy = self._anchor_y - centroid[1]
                if abs(dy) >= self.config.volume_deadzone_px:
                    step = 1 if dy > 0 else -1
                    self.backend.change_volume(step)
                    self._last_volume_time = t
                    self._anchor_y = centroid[1]
                    action_status = "VOLUME UP" if step > 0 else "VOLUME DOWN"
                else:
                    action_status = "VOLUME (neutral)"

        self._prev_stable = stable
        return action_status


def draw_virtual_mouse_hud(
    recognizer: GestureRecognizer,
    frame: np.ndarray,
    pred: PredictionResult,
    fps: float,
    controller: VirtualMouseController,
    action_status: str,
) -> np.ndarray:
    canvas = recognizer.draw_prediction_hud(
        frame, pred, fps=fps, stable_label=controller.debouncer.current_label
    )
    h = canvas.shape[0]
    mode_color = (0, 255, 140) if controller.is_active else (0, 165, 255)
    cv2.putText(
        canvas,
        f"Mouse: {action_status}",
        (12, 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        mode_color,
        2,
    )
    cv2.putText(
        canvas,
        "[A] Manual On/Off  [S] SegMethod  [X/ESC] Emergency Stop  [Q] Quit",
        (12, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (240, 240, 240),
        1,
    )
    return canvas


def run_virtual_mouse(
    model_path: Path = Path("models/gesture_cnn.keras"),
    method: SegmentationMethod = "ycrcb",
    camera_index: int = 0,
    threshold: float = 0.75,
    debounce_frames: int = 3,
    mask_roi: bool = False,
) -> None:
    recognizer = GestureRecognizer(
        model_path=model_path,
        seg_config=SegmentationConfig(method=method, apply_mask_to_roi=mask_roi),
        confidence_threshold=threshold,
    )
    controller = VirtualMouseController(
        config=VirtualMouseConfig(
            confidence_threshold=threshold,
            debounce_frames=debounce_frames,
        )
    )
    fps_counter = FPSCounter()
    method_idx = VALID_METHODS.index(method)

    with WebcamCapture(CaptureConfig(camera_index=camera_index)) as cam:
        try:
            while True:
                ok, frame = cam.read()
                if not ok or frame is None:
                    break

                pred = recognizer.predict_frame(frame)
                action_status = controller.process(pred)
                vis = draw_virtual_mouse_hud(
                    recognizer, frame, pred, fps_counter.tick(), controller, action_status
                )
                cv2.imshow("Phase 7: Virtual Mouse", vis)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("x"):
                    controller.trigger_emergency_stop()
                    break
                if key == ord("a"):
                    controller.toggle_manual()
                elif key == ord("s"):
                    method_idx = (method_idx + 1) % len(VALID_METHODS)
                    recognizer.segmenter.set_method(VALID_METHODS[method_idx])
        finally:
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7: Virtual Mouse CNN controller.")
    parser.add_argument("--model-path", type=Path, default=Path("models/gesture_cnn.keras"))
    parser.add_argument("--method", choices=VALID_METHODS, default="ycrcb")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--debounce", type=int, default=3)
    parser.add_argument("--mask-roi", action="store_true")
    args = parser.parse_args()

    run_virtual_mouse(
        model_path=args.model_path,
        method=args.method,
        camera_index=args.camera,
        threshold=args.threshold,
        debounce_frames=args.debounce,
        mask_roi=args.mask_roi,
    )


if __name__ == "__main__":
    main()
