"""Background QThread pipeline for webcam capture, hand tracking, overlay drawing, and classification."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from app.config import AppConfig, RecognitionMode
from camera.camera_manager import CameraError, CameraManager
from detection.calibration import CalibrationProfile, CalibrationSession
from detection.gesture_classifier import GestureClassifier
from detection.hand_detector import HAND_CONNECTIONS, HandDetector, HandDetectorError
from detection.models import (
    DetectedHand,
    DetectionStatus,
    FingerCountResult,
    GestureDecision,
    GestureType,
    INDEX_TIP,
    MIDDLE_TIP,
    PINKY_TIP,
    RING_TIP,
    THUMB_TIP,
    WRIST,
)
from utils.performance import PerformanceMonitor, PerformanceSnapshot


_FINGER_TIP_MAP: tuple[tuple[str, int], ...] = (
    ("thumb", THUMB_TIP),
    ("index", INDEX_TIP),
    ("middle", MIDDLE_TIP),
    ("ring", RING_TIP),
    ("pinky", PINKY_TIP),
)


@dataclass
class FrameUpdate:
    """Payload delivered to the UI after each processed frame."""

    decision: GestureDecision
    perf: PerformanceSnapshot


class FrameProcessorThread(QThread):
    """Worker thread running OpenCV capture + MediaPipe inference + gesture classification."""

    frame_ready = Signal(QImage)
    update_ready = Signal(object)  # FrameUpdate
    camera_status_changed = Signal(bool, str)
    calibration_progress = Signal(float, str)
    calibration_finished = Signal(object, object)  # CalibrationResult, CalibrationProfile | None
    error_occurred = Signal(str)

    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self._config_lock = threading.Lock()
        self._config = AppConfig.from_dict(config.to_dict())
        self._running = False
        self._calibration: CalibrationSession | None = None
        self._cal_start_pending = False
        self._cal_duration = 3.5
        self._reset_requested = False

    def update_config(self, config: AppConfig) -> None:
        """Thread-safely update runtime configuration."""
        with self._config_lock:
            self._config = AppConfig.from_dict(config.to_dict())

    def request_calibration(self, duration_seconds: float = 3.5) -> None:
        """Start an interactive 6-7 calibration recording window on the worker thread."""
        with self._config_lock:
            self._cal_duration = float(duration_seconds)
            self._cal_start_pending = True

    def cancel_calibration(self) -> None:
        """Cancel an active calibration session."""
        with self._config_lock:
            self._cal_start_pending = False
            if self._calibration is not None:
                self._calibration.cancel()
                self._calibration = None

    def request_reset(self) -> None:
        """Request resetting motion/stabilization buffers."""
        with self._config_lock:
            self._reset_requested = True

    def stop(self) -> None:
        """Signal the thread to stop and wait cleanly for resources to release."""
        self._running = False
        self.wait(4000)

    def run(self) -> None:
        self._running = True
        with self._config_lock:
            cfg = AppConfig.from_dict(self._config.to_dict())

        camera = CameraManager(cfg.camera)
        detector: HandDetector | None = None
        classifier = GestureClassifier(cfg)
        perf_mon = PerformanceMonitor(window_size=30)

        try:
            detector = HandDetector(cfg.detection)
            camera.open()
        except (HandDetectorError, CameraError) as exc:
            self.camera_status_changed.emit(False, "Camera Error")
            self.error_occurred.emit(str(exc))
            if detector is not None:
                detector.close()
            camera.close()
            self._running = False
            return

        self.camera_status_changed.emit(True, "Connected")
        target_interval = 1.0 / max(10, cfg.camera.target_fps)

        try:
            while self._running:
                loop_start = time.perf_counter()
                now_mono = time.monotonic()

                with self._config_lock:
                    latest_cfg = self._config
                    start_cal = self._cal_start_pending
                    cal_dur = self._cal_duration
                    reset_req = self._reset_requested
                    self._cal_start_pending = False
                    self._reset_requested = False

                if reset_req:
                    classifier.reset()
                    detector.reset_smoothing()

                # Sync dynamic config updates cleanly
                if latest_cfg.mode != classifier.config.mode or latest_cfg.motion != classifier.config.motion or latest_cfg.detection != classifier.config.detection or latest_cfg.speech != classifier.config.speech:
                    classifier.update_config(AppConfig.from_dict(latest_cfg.to_dict()))
                camera.config = latest_cfg.camera

                if start_cal:
                    self._calibration = CalibrationSession(duration_seconds=cal_dur)
                    self._calibration.start(now_mono)

                try:
                    ok, frame = camera.read_frame()
                except CameraError as exc:
                    self.camera_status_changed.emit(False, "Disconnected")
                    self.error_occurred.emit(str(exc))
                    break

                if not ok or frame is None:
                    time.sleep(0.005)
                    continue

                hands = detector.detect(frame, now_mono)

                if self._calibration is not None and self._calibration.is_active:
                    finished = self._calibration.record(hands, now_mono)
                    prog = self._calibration.progress(now_mono)
                    hint = (
                        "Bounce your hand up & down in the 6-7 rhythm..."
                        if hands
                        else "Hold your hand clearly inside the frame!"
                    )
                    self.calibration_progress.emit(prog, hint)
                    decision = GestureDecision(
                        gesture_type=GestureType.NONE,
                        label="CALIBRATING...",
                        speech_text="",
                        should_speak=False,
                        finger_count=None,
                        finger_states={k: False for k, _ in _FINGER_TIP_MAP},
                        confidence=0.0,
                        status=DetectionStatus.CALIBRATING,
                        hands_detected=len(hands),
                        timestamp=now_mono,
                    )
                    finger_results: list[FingerCountResult] = []
                    if finished:
                        cal_result, cal_profile = self._calibration.finalize(classifier.config.motion)
                        self._calibration = None
                        if cal_result.success and cal_result.config is not None:
                            classifier.config.motion = cal_result.config
                            classifier.motion_tracker.update_config(cal_result.config)
                            classifier.motion_tracker.reset()
                        self.calibration_finished.emit(cal_result, cal_profile)
                else:
                    decision, finger_results = classifier.classify(hands, now_mono)

                proc_duration = time.perf_counter() - loop_start
                perf = perf_mon.tick(proc_duration)

                annotated = self._draw_overlays(
                    frame=frame,
                    hands=hands,
                    finger_results=finger_results,
                    decision=decision,
                    mode=classifier.config.mode,
                    fps=perf.fps,
                )

                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                # Copy into QImage so buffer remains valid after loop iteration
                qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()

                self.frame_ready.emit(qimg)
                self.update_ready.emit(FrameUpdate(decision=decision, perf=perf))

                elapsed = time.perf_counter() - loop_start
                sleep_s = target_interval - elapsed
                if sleep_s > 0.001:
                    time.sleep(sleep_s)
        finally:
            self._running = False
            camera.close()
            if detector is not None:
                detector.close()
            self.camera_status_changed.emit(False, "Stopped")

    @staticmethod
    def _draw_overlays(
        frame: np.ndarray,
        hands: list[DetectedHand],
        finger_results: list[FingerCountResult],
        decision: GestureDecision,
        mode: RecognitionMode,
        fps: float,
    ) -> np.ndarray:
        """Render futuristic landmark skeletons, raised finger highlights, brackets, and wrist trail."""
        out = frame.copy()
        h, w = out.shape[:2]

        # Color palette (BGR in OpenCV)
        electric_blue = (255, 200, 30)   # #1EC8FF
        neon_purple = (247, 85, 168)     # #A855F7
        emerald = (140, 235, 80)
        dim_slate = (130, 130, 155)
        white = (245, 248, 255)

        # Draw 6-7 wrist motion trail when available
        if (
            mode in (RecognitionMode.SIX_SEVEN, RecognitionMode.BOTH)
            and decision.motion_analysis is not None
            and len(decision.motion_analysis.wrist_trail) >= 2
        ):
            trail = decision.motion_analysis.wrist_trail
            n_pts = len(trail)
            for i in range(1, n_pts):
                p1 = (int(trail[i - 1][0] * w), int(trail[i - 1][1] * h))
                p2 = (int(trail[i][0] * w), int(trail[i][1] * h))
                ratio = i / n_pts
                color = (
                    int(electric_blue[0] * ratio + neon_purple[0] * (1.0 - ratio)),
                    int(electric_blue[1] * ratio + neon_purple[1] * (1.0 - ratio)),
                    int(electric_blue[2] * ratio + neon_purple[2] * (1.0 - ratio)),
                )
                thickness = max(2, int(2 + 4 * ratio))
                cv2.line(out, p1, p2, color, thickness, cv2.LINE_AA)

        for idx, hand in enumerate(hands):
            pts = hand.landmarks[:, :2]
            px_pts = [(int(np.clip(x * w, 0, w - 1)), int(np.clip(y * h, 0, h - 1))) for x, y in pts]

            # Corner-bracket bounding box
            x1 = max(8, int(hand.bbox[0] * w) - 14)
            y1 = max(8, int(hand.bbox[1] * h) - 14)
            x2 = min(w - 8, int(hand.bbox[2] * w) + 14)
            y2 = min(h - 8, int(hand.bbox[3] * h) + 14)
            box_color = neon_purple if decision.gesture_type == GestureType.SIX_SEVEN else electric_blue
            _draw_corner_brackets(out, x1, y1, x2, y2, box_color, length=20, thickness=2)

            # Skeleton connections
            for start_i, end_i in HAND_CONNECTIONS:
                cv2.line(out, px_pts[start_i], px_pts[end_i], electric_blue, 2, cv2.LINE_AA)

            # Finger states for highlighting
            fc = finger_results[idx] if idx < len(finger_results) else None
            tip_indices = {tip_i: name for name, tip_i in _FINGER_TIP_MAP}

            for lm_i, pt in enumerate(px_pts):
                if lm_i in tip_indices:
                    fname = tip_indices[lm_i]
                    is_up = bool(fc and fc.is_valid and fc.finger_states.get(fname, False))
                    if is_up:
                        cv2.circle(out, pt, 12, neon_purple, 2, cv2.LINE_AA)
                        cv2.circle(out, pt, 6, emerald, -1, cv2.LINE_AA)
                    else:
                        cv2.circle(out, pt, 5, dim_slate, -1, cv2.LINE_AA)
                elif lm_i == WRIST:
                    cv2.circle(out, pt, 8, neon_purple, -1, cv2.LINE_AA)
                    cv2.circle(out, pt, 11, white, 1, cv2.LINE_AA)
                else:
                    cv2.circle(out, pt, 3, white, -1, cv2.LINE_AA)

            # Handedness + finger count tag near top of bracket
            tag = hand.handedness
            if fc and fc.is_valid:
                tag = f"{hand.handedness} • {fc.count}"
            cv2.putText(
                out,
                tag,
                (x1, max(24, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                white,
                2,
                cv2.LINE_AA,
            )

        # Compact FPS pill in top-right of camera feed
        fps_text = f"{fps:0.1f} FPS"
        cv2.rectangle(out, (w - 118, 12), (w - 12, 42), (18, 21, 33), -1)
        cv2.rectangle(out, (w - 118, 12), (w - 12, 42), electric_blue, 1)
        cv2.putText(
            out,
            fps_text,
            (w - 106, 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            white,
            1,
            cv2.LINE_AA,
        )
        return out


def _draw_corner_brackets(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    length: int = 18,
    thickness: int = 2,
) -> None:
    """Draw sleek HUD corner brackets around a bounding box."""
    # Top-left
    cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness, cv2.LINE_AA)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness, cv2.LINE_AA)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness, cv2.LINE_AA)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness, cv2.LINE_AA)
