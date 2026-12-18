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
    DetectedPose,
    DetectionStatus,
    FingerCountResult,
    GestureDecision,
    GestureType,
    INDEX_TIP,
    MIDDLE_TIP,
    PINKY_TIP,
    POSE_LEFT_ELBOW,
    POSE_LEFT_SHOULDER,
    POSE_LEFT_WRIST,
    POSE_RIGHT_ELBOW,
    POSE_RIGHT_SHOULDER,
    POSE_RIGHT_WRIST,
    RING_TIP,
    THUMB_TIP,
    WRIST,
)
from detection.pose_detector import PoseDetector, PoseDetectorError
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
    asl_model_reloaded = Signal(object, str)  # ASLModelStatus, message
    asl_personalization_reloaded = Signal(object)  # list[str] calibrated letters
    asl_samples_captured = Signal(object)  # dict {purpose, samples, last_label}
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
        self._asl_reload_requested = False
        self._asl_pers_reload_requested = False
        self._asl_sample_target = 0
        self._asl_sample_purpose = "personalization"
        self._asl_sample_buffer: list[np.ndarray] = []
        self._asl_sample_last_t = 0.0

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

    def request_asl_model_reload(self) -> None:
        """Request reloading the ASL classifier model on the worker thread."""
        with self._config_lock:
            self._asl_reload_requested = True

    def request_personalization_reload(self) -> None:
        """Request reloading adaptive ASL personalization profiles."""
        with self._config_lock:
            self._asl_pers_reload_requested = True

    def request_asl_sample_capture(
        self,
        count: int = 5,
        purpose: str = "personalization",
    ) -> None:
        """Capture `count` spaced live 96-dim ASL feature vectors from the camera."""
        with self._config_lock:
            self._asl_sample_target = max(1, int(count))
            self._asl_sample_purpose = str(purpose)
            self._asl_sample_buffer = []
            self._asl_sample_last_t = 0.0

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
        pose_detector: PoseDetector | None = None
        classifier = GestureClassifier(cfg)
        perf_mon = PerformanceMonitor(window_size=30)

        try:
            detector = HandDetector(cfg.detection)
            pose_detector = PoseDetector(cfg.pose)
            camera.open()
        except (HandDetectorError, PoseDetectorError, CameraError) as exc:
            self.camera_status_changed.emit(False, "Camera Error")
            self.error_occurred.emit(str(exc))
            if detector is not None:
                detector.close()
            if pose_detector is not None:
                pose_detector.close()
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
                    asl_reload_req = self._asl_reload_requested
                    asl_pers_reload_req = self._asl_pers_reload_requested
                    self._cal_start_pending = False
                    self._reset_requested = False
                    self._asl_reload_requested = False
                    self._asl_pers_reload_requested = False

                if reset_req:
                    classifier.reset()
                    detector.reset_smoothing()
                    if pose_detector is not None:
                        pose_detector.reset_smoothing()

                # Sync dynamic config updates cleanly
                if (
                    latest_cfg.mode != classifier.config.mode
                    or latest_cfg.motion != classifier.config.motion
                    or latest_cfg.huss != classifier.config.huss
                    or latest_cfg.asl != classifier.config.asl
                    or latest_cfg.detection != classifier.config.detection
                    or latest_cfg.speech != classifier.config.speech
                ):
                    classifier.update_config(AppConfig.from_dict(latest_cfg.to_dict()))
                camera.config = latest_cfg.camera

                if asl_reload_req:
                    st, msg = classifier.asl_detector.reload_model(latest_cfg.asl.model_path)
                    self.asl_model_reloaded.emit(st, msg)

                if asl_pers_reload_req:
                    letters = classifier.asl_detector.reload_personalization()
                    self.asl_personalization_reloaded.emit(letters)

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
                pose: DetectedPose | None = None
                if (
                    pose_detector is not None
                    and not (self._calibration is not None and self._calibration.is_active)
                    and (
                        classifier.config.mode == RecognitionMode.HUSS
                        or (
                            classifier.config.mode == RecognitionMode.ASL
                            and classifier.config.asl.multimodal_pose_enabled
                        )
                    )
                ):
                    pose = pose_detector.detect(frame, now_mono)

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
                    decision, finger_results = classifier.classify(hands, now_mono, pose=pose)

                # Capture live ASL feature samples if requested for personalization or collection
                with self._config_lock:
                    sample_target = self._asl_sample_target
                    sample_purpose = self._asl_sample_purpose
                if sample_target > 0:
                    feat = classifier.asl_detector.last_valid_features
                    if feat is not None and (now_mono - self._asl_sample_last_t) >= 0.20:
                        self._asl_sample_last_t = now_mono
                        self._asl_sample_buffer.append(np.array(feat, dtype=np.float32))
                        if len(self._asl_sample_buffer) >= sample_target:
                            captured = list(self._asl_sample_buffer)
                            with self._config_lock:
                                self._asl_sample_target = 0
                                self._asl_sample_buffer = []
                            self.asl_samples_captured.emit(
                                {
                                    "purpose": sample_purpose,
                                    "samples": captured,
                                    "detected_letter": (
                                        decision.asl_result.current_letter
                                        if decision.asl_result is not None
                                        else None
                                    ),
                                }
                            )

                proc_duration = time.perf_counter() - loop_start
                perf = perf_mon.tick(proc_duration)

                annotated = (
                    self._draw_overlays(
                        frame=frame,
                        hands=hands,
                        finger_results=finger_results,
                        decision=decision,
                        mode=classifier.config.mode,
                        fps=perf.fps,
                        pose=pose,
                    )
                    if latest_cfg.camera.show_landmarks
                    else frame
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
            if pose_detector is not None:
                pose_detector.close()
            self.camera_status_changed.emit(False, "Stopped")

    @staticmethod
    def _draw_overlays(
        frame: np.ndarray,
        hands: list[DetectedHand],
        finger_results: list[FingerCountResult],
        decision: GestureDecision,
        mode: RecognitionMode,
        fps: float,
        pose: DetectedPose | None = None,
    ) -> np.ndarray:
        """Render clean, restrained landmark overlays matching the medium-blue utility palette."""
        out = frame.copy()
        h, w = out.shape[:2]

        # OpenCV uses BGR ordering
        med_blue = (201, 120, 52)     # #3478C9
        primary_blue = (181, 102, 40) # #2866B5
        success_green = (83, 134, 35) # #238653
        muted_slate = (150, 128, 113) # #718096
        white = (255, 255, 255)

        # Clean upper-body forearm tracking when HUSS mode is active
        if mode == RecognitionMode.HUSS and pose is not None:
            pts_p = pose.landmarks[:, :2]
            vis = pose.visibility

            def _pt(idx: int) -> tuple[int, int]:
                return (
                    int(np.clip(pts_p[idx, 0] * w, 0, w - 1)),
                    int(np.clip(pts_p[idx, 1] * h, 0, h - 1)),
                )

            huss_info = decision.huss_analysis
            crossed = bool(huss_info and huss_info.is_crossed)
            arm_color = success_green if crossed else med_blue

            pairs = (
                (POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER),
                (POSE_LEFT_SHOULDER, POSE_LEFT_ELBOW),
                (POSE_LEFT_ELBOW, POSE_LEFT_WRIST),
                (POSE_RIGHT_SHOULDER, POSE_RIGHT_ELBOW),
                (POSE_RIGHT_ELBOW, POSE_RIGHT_WRIST),
            )
            for a_i, b_i in pairs:
                if vis[a_i] >= 0.35 and vis[b_i] >= 0.35:
                    thick = 3 if a_i in (POSE_LEFT_ELBOW, POSE_RIGHT_ELBOW) else 2
                    cv2.line(out, _pt(a_i), _pt(b_i), arm_color, thick, cv2.LINE_AA)

            for joint_i in (
                POSE_LEFT_SHOULDER,
                POSE_RIGHT_SHOULDER,
                POSE_LEFT_ELBOW,
                POSE_RIGHT_ELBOW,
                POSE_LEFT_WRIST,
                POSE_RIGHT_WRIST,
            ):
                if vis[joint_i] >= 0.35:
                    r = 6 if joint_i in (POSE_LEFT_WRIST, POSE_RIGHT_WRIST) else 4
                    cv2.circle(out, _pt(joint_i), r, arm_color, -1, cv2.LINE_AA)
                    cv2.circle(out, _pt(joint_i), r + 1, white, 1, cv2.LINE_AA)

        # Hand skeleton & raised-finger indicators
        for idx, hand in enumerate(hands):
            pts = hand.landmarks[:, :2]
            px_pts = [(int(np.clip(x * w, 0, w - 1)), int(np.clip(y * h, 0, h - 1))) for x, y in pts]

            for start_i, end_i in HAND_CONNECTIONS:
                cv2.line(out, px_pts[start_i], px_pts[end_i], med_blue, 2, cv2.LINE_AA)

            fc = finger_results[idx] if idx < len(finger_results) else None
            tip_indices = {tip_i: name for name, tip_i in _FINGER_TIP_MAP}

            for lm_i, pt in enumerate(px_pts):
                if lm_i in tip_indices:
                    fname = tip_indices[lm_i]
                    is_up = bool(fc and fc.is_valid and fc.finger_states.get(fname, False))
                    if is_up:
                        cv2.circle(out, pt, 7, success_green, -1, cv2.LINE_AA)
                        cv2.circle(out, pt, 8, white, 1, cv2.LINE_AA)
                    else:
                        cv2.circle(out, pt, 4, muted_slate, -1, cv2.LINE_AA)
                elif lm_i == WRIST:
                    cv2.circle(out, pt, 6, primary_blue, -1, cv2.LINE_AA)
                    cv2.circle(out, pt, 7, white, 1, cv2.LINE_AA)
                else:
                    cv2.circle(out, pt, 3, white, -1, cv2.LINE_AA)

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
